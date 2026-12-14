"""Countercheck whether microscopic input perturbations can masquerade as memory.

Compare order AB vs BA to AB vs A'B where A' changes one patch feature vector
by a small amount. Test workspace involvement with the same subsequent events.
This study uses fresh seeds, random features, and no parameter updates.
"""
import hashlib
import json
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F

from .network import Core, State, View
from .retention import LAGS


SEEDS = (1447, 1861, 2311, 2399, 2767)
ARMS = ("reference", "reverse", "jitter", "same", "swap_workspace", "equal_workspace")


def compare(tensor, arm):
    a, b = tensor.chunk(len(ARMS))[0], tensor.chunk(len(ARMS))[arm]
    return (a - b).flatten(1).square().mean(-1).sqrt()


@torch.inference_mode()
def run(seed, size):
    torch.manual_seed(seed)
    net = Core().eval()
    c = net.c
    b = len(ARMS) * size

    def repeated(*shape):
        return torch.randn((size, *shape)).repeat(len(ARMS), *([1] * len(shape)))

    def update(s, tokens, action):
        view = View(tokens, torch.ones(tokens.shape[:2], dtype=torch.bool),
                    torch.zeros(b, c.body), torch.ones(b, c.body, dtype=torch.bool),
                    torch.ones(b, 1, dtype=torch.bool))
        s = net.observe(net.predict(s, action, torch.ones(b)), view).state
        return net.think(s, torch.empty(b, 0, c.width), torch.empty(b, 0, dtype=torch.bool))

    a, z = torch.randn(2, size, 8, c.width)
    perturbed = a.clone()
    perturbed[:, 0] += .01 * torch.randn_like(a[:, 0])
    no_action = torch.zeros(b, c.action)
    first = torch.cat((a, z, perturbed, a, a, z))
    second = torch.cat((z, a, z, z, z, a))
    s = update(update(net.initial(b), first, no_action), second, no_action)
    # Exchange workspace only between AB and BA. The remaining state is unchanged.
    entries = list(s.workspace.chunk(len(ARMS)))
    entries[4], entries[5] = entries[1], entries[0]
    s = s._replace(workspace=torch.cat(entries))
    options = repeated(4, c.action)
    results = {}
    for lag in range(1, max(LAGS) + 1):
        s = update(s, repeated(8, c.width), repeated(c.action))
        if lag not in LAGS:
            continue
        p = net.propose(s, options, torch.ones(b, 4, dtype=torch.bool), torch.ones(b))
        prob = p.logits.softmax(-1).chunk(len(ARMS))
        effect = p.logits[:, :-1].softmax(-1).chunk(len(ARMS))
        metrics = {}
        for j, arm in enumerate(ARMS[1:], 1):
            metrics[arm] = dict(
                action_tv=((prob[0] - prob[j]).abs().sum(-1) / 2).tolist(),
                conditional_tv=((effect[0] - effect[j]).abs().sum(-1) / 2).tolist(),
                argmax_difference=(prob[0].argmax(-1) != prob[j].argmax(-1)).tolist(),
                prediction_rms=compare(p.forecast.mean.view(b, 4, -1), j).tolist(),
                workspace_rms=compare(s.workspace, j).tolist())
        if max(metrics["same"]["action_tv"]) > 1e-6:
            raise RuntimeError("identical controls diverged")
        w = F.normalize(s.workspace[:size], dim=-1)
        gram = w @ w.transpose(-1, -2)
        off = ~torch.eye(c.slots, dtype=torch.bool)
        degree = c.slots ** 2 / gram.square().sum((1, 2))
        metrics["workspace"] = dict(slot_cosine=gram[:, off].mean(1).tolist(),
                                    participation_ratio=degree.tolist())
        results[lag] = metrics
    return results


def report():
    torch.set_num_threads(2)
    size = 8
    runs = [run(s, size) for s in SEEDS]
    def aggregate(selected, t):
        result = {}
        for arm, metrics in selected[0][t].items():
            result[arm] = {}
            for k in metrics:
                values = [v for r in selected for v in r[t][arm][k]]
                result[arm][k] = sum(values) if k == "argmax_difference" else statistics.median(values)
        return result
    return dict(network=hashlib.sha256(Path(__file__).with_name("network.py").read_bytes()).hexdigest(),
                torch=str(torch.__version__), seeds=SEEDS, pairs_per_seed=size, threads=2,
                source="random standardized features", updates=0,
                perturbation="One of eight initial patch vectors has additive Gaussian noise of SD .01.",
                counts="argmax_difference is a count, other fields are medians, pairs share weights.",
                participation_ratio="Trace squared divided by squared Frobenius norm of normalized slot Gram matrix.",
                medians={t:aggregate(runs,t) for t in LAGS},
                by_seed={seed:{t:aggregate([r], t) for t in LAGS} for seed,r in zip(SEEDS,runs)})


if __name__ == "__main__":
    print(json.dumps(report(), indent=2, allow_nan=False))
