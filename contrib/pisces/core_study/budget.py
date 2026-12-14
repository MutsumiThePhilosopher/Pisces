"""Synthetic fit check only. No parameter updates, datasets, desktop access or network."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import time

import torch

from .network import Core, View


def sample(c, batch, device, patches=32, recall=4, options=4):
    def normal(*dims):
        return torch.randn((batch, *dims), device=device)

    view = View(normal(patches, c.width), normal(patches) > -.5,
                normal(c.body), normal(c.body) > -1., normal(1) > -.5)
    return (normal(c.action), normal(1).exp(), view, normal(recall, c.width),
            normal(recall) > -.5, normal(options, c.action), normal(options) > -.5)


def tick(core, state, frame):
    a, dt, view, recalled, readable, options, allowed = frame
    plan = core.predict(state, a, dt)
    update = core.observe(plan, view)
    thinking = core.think(update.state, recalled, readable)
    proposed = core.propose(thinking, options, allowed, dt)
    return update, thinking, proposed


def probe_loss(update, proposals):
    # Exercise every control path for memory accounting. Never optimize this score.
    return (update.error.mean() + update.divergence.mean()
            + proposals.logits.log_softmax(-1)[:, -1].neg().mean()
            + proposals.focus.square().mean() + proposals.recall.square().mean())


def nbytes(xs):
    return sum(x.numel() * x.element_size() for x in xs)


def gradients(core, batch, steps, device):
    p = tuple(core.parameters())
    core.zero_grad(set_to_none=True)
    # Reserve the two FP32 moment arrays a conventional AdamW would use.
    moments = tuple((torch.zeros_like(w), torch.zeros_like(w)) for w in p)
    state = core.initial(batch)
    costs = []
    for _ in range(steps):
        update, state, outputs = tick(core, state, sample(core.c, batch, device))
        costs.append(probe_loss(update, outputs))
    loss = torch.stack(costs).mean()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter()
    missing = [name for name, w in core.named_parameters() if w.grad is None]
    if missing:
        raise RuntimeError("unconnected: " + ", ".join(missing))
    norms = torch.stack([w.grad.detach().norm() for w in p])
    if not torch.isfinite(norms).all() or not torch.isfinite(loss):
        raise RuntimeError("non-finite gradient or loss")
    return dict(probe_loss=round(loss.item(), 6), backward_ended=elapsed,
                moment_reservation=nbytes(x for pair in moments for x in pair),
                gradient_bytes=nbytes(w.grad for w in p),
                gradient_tensors=len(p), nonzero_gradient_tensors=(norms > 0).sum().item())


def summary_ms(values):
    return {f"p{q}": round(sorted(values)[math.ceil(len(values)*q/100) - 1] * 1e3, 3)
            for q in (50, 95, 99)}


@torch.inference_mode()
def latency(core, device, samples):
    # Exclude input generation. This is not capture-to-actuation latency.
    frame = sample(core.c, 1, device)
    s = core.initial()
    ticks = []
    branches = []
    generator = torch.Generator(device=device).manual_seed(68)
    a = frame[-2].repeat_interleave(2, 1).transpose(0, 1)
    actions = torch.stack((a[:, 0], a[:, 0], a[:, 0]))
    horizon = torch.ones((3, 8), device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    for i in range(samples + 4):
        sync()
        start = time.perf_counter()
        _, s, _ = tick(core, s, frame)
        sync()
        end = time.perf_counter()
        # Four first actions, two branches per action, three open-loop steps.
        tiled = type(s)(*(x.expand(8, *x.shape[1:]) for x in s))
        core.imagine(tiled, actions, horizon, generator)
        sync()
        if i >= 4:
            ticks.append(end - start)
            branches.append(time.perf_counter() - end)
    return dict(samples=samples, tick_ms=summary_ms(ticks), imagine_24_ms=summary_ms(branches))


def run(device, batch, steps, samples, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(57013)
    core = Core().to(device)
    count = sum(p.numel() for p in core.parameters())
    report = dict(device=device.type, torch=str(torch.__version__), python=platform.python_version(),
                  architecture_sha256=hashlib.sha256(Path(__file__).with_name("network.py").read_bytes()).hexdigest(),
                  probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  seed=57013, dtype="float32", parameters=count,
                  weights_bytes=nbytes(core.parameters()), state_bytes=nbytes(core.initial()),
                  batch=batch, events=steps, patches=32, recalled=4, candidates=4, threads=threads,
                  updates=0, source="random", dimensions=vars(core.c))
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        report.update(gpu=torch.cuda.get_device_name(), cuda_runtime=torch.version.cuda,
                      total_bytes=total, free_after_init=free)
        torch.cuda.reset_peak_memory_stats()
    if samples:
        report.update(latency(core.eval(), device, samples))
    if cuda:
        torch.cuda.synchronize()
        report["inference_peak_allocated"] = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    measured = gradients(core.train(), batch, steps, device)
    report["forward_backward_s"] = round(measured.pop("backward_ended") - start, 4)
    report.update(measured)
    if cuda:
        report.update(peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved(),
                      free_after_backward=torch.cuda.mem_get_info()[0])
    report["process_maxrss_KiB_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not (1 <= args.batch <= 32 and 2 <= args.steps <= 512 and 0 <= args.samples <= 512
            and 1 <= args.threads <= 8):
        parser.error("outside probe limits")
    result = run(torch.device(args.device), args.batch, args.steps, args.samples, args.threads)
    print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
