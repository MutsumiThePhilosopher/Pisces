"""Reproducible two-segment training, validation, and restart checks."""

import random
import time

from . import data
from .artifacts import load, lock_config, write
from .evaluation import evaluate
from .statistics import rank


def sample(tok, case):
    from .train import Sample
    return Sample(data.history(tok, case), data.reference(tok, case))


def training_cases(context, step, hold):
    # One trigger and one non-trigger world, preserving cancellation and no-job rows.
    rng = random.Random(context.args.seed + step * 7919)
    worlds = context.manifest["splits"]["train"]
    indices = [rng.randrange(parity, len(worlds), 2) for parity in (0, 1)]
    source = data.cases(context.manifest, "train", hold)
    return [case for i in indices for case in source[i * 4:i * 4 + 4]]


def _make_trainer(context):
    from .train import Trainer
    return Trainer(context.engine, seed=context.args.seed, microbatch=context.args.microbatch,
                   cutoff=context.cutoff)


def smoke_update(context, root):
    import torch
    from .train import WriterGradientError
    config = context.checkpoint_config()
    trainer = _make_trainer(context)
    checkpoint = root / "last.pt"
    cases = training_cases(context, 0, 8)
    samples = [sample(context.tok, c) for c in cases]
    if checkpoint.exists():
        report = load(root / "steps.json")
    else:
        try:
            trainer.update(samples[:1], detach_writer=True)
        except WriterGradientError as exc:
            negative = str(exc)
        else:
            raise RuntimeError("Disconnected assignment was accepted.")
        if trainer.step != 0:
            raise RuntimeError("Failed writer check modified the update counter.")
        if context.engine.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        update = trainer.update(samples)
        context.identify()
        report = dict(detached_writer_detected=negative, update=update, model_id=context.model_id,
                      cases=[c.id for c in cases], training_precision=context.args.precision,
                      peak_bytes=torch.cuda.max_memory_allocated() if context.engine.device.type == "cuda" else None)
        write(root / "steps.json", report)
        trainer.save(checkpoint, config)
    recovered = _make_trainer(context)
    recovered.load(checkpoint, config)
    context.identify()
    if (recovered.step != 1 or context.model_id != report["model_id"]
            or not recovered.optimizer.state):
        raise RuntimeError("Training restart verification failed.")
    context.engine.memory.zero_grad(set_to_none=True)
    return dict(**report, recovered_step=recovered.step, optimizer_slots=len(recovered.optimizer.state))


def fit(context, root, *, steps=256, validation_count=4):
    if not 1 <= steps <= 256:
        raise ValueError("Choose between 1 and 256 updates.")
    trainer = _make_trainer(context)
    config = context.checkpoint_config()
    lock_config(root / "config.json", dict(**config, precision=context.args.precision,
                                          microbatch=context.args.microbatch, validation_count=validation_count,
                                          effective_batch=8, lr=0.0003, max_grad_norm=1, thought_labels=False))
    last = root / "last.pt"
    progress = root / "progress.json"
    if last.exists():
        trainer.load(last, config)
    status = load(progress) if progress.exists() else dict(best=None, best_step=None, stale=0, validated=0)
    if trainer.step < status["validated"] or trainer.step > steps:
        raise ValueError("Progress, checkpoint and update limit disagree.")
    status["step"] = trainer.step
    start = time.monotonic()
    checkpoints = set(range(16, 257, 32)) | {steps}
    validations = data.cases(context.manifest, "validation", 16, count=validation_count)
    while True:
        at_boundary = trainer.step in checkpoints and trainer.step > status["validated"]
        if at_boundary:
            trainer.save(last, config)
            if trainer.step == 16:
                trainer.save(root / "early.pt", config)
            context.identify()
            rows = evaluate(context, root / "validation" / str(trainer.step), validations, [context.kind])
            score = rank(rows)
            status.update(stale=status["stale"] + 1, validated=trainer.step)
            if status["best"] is None or score > status["best"]:
                trainer.save(root / "best.pt", config)
                status.update(best=score, best_step=trainer.step, stale=0)
            write(progress, status)
            start = time.monotonic()
        if trainer.step >= steps or status["stale"] >= 3:
            break
        if context.cutoff.remaining() <= max(1.0, status.get("last_step_seconds", 0) * 1.3):
            break
        hold = 8 if trainer.step < 8 else 16 if trainer.step < 16 else 64
        cases = training_cases(context, trainer.step, hold)
        try:
            metrics = trainer.update([sample(context.tok, c) for c in cases])
        except TimeoutError:
            status["incomplete_step"] = trainer.step + 1
            break
        except (RuntimeError, ValueError) as exc:
            if trainer.step:
                trainer.save(last, config)
            status.update(failure=type(exc).__name__, error=str(exc), incomplete_step=trainer.step + 1)
            write(progress, status)
            raise
        status.pop("incomplete_step", None)
        status.pop("failure", None)
        status.pop("error", None)
        metrics.update(hold=hold, cases=[c.id for c in cases])
        write(root / "steps" / f"{trainer.step:04d}.json", metrics)
        status.update(last_step_seconds=metrics["seconds"], step=trainer.step)
        if time.monotonic() - start >= 900 or trainer.step == 1:
            trainer.save(last, config)
            write(progress, status)
            start = time.monotonic()
        print(f"update {trainer.step}  {metrics['loss']:.6f}  {metrics['seconds']:.2f}s", flush=True)
    if trainer.step:
        trainer.save(last, config)
    status["step"] = trainer.step
    write(progress, status)
    return status
