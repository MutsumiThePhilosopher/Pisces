"""MAG v0.3 unified offline experiment runner."""

import argparse
import json
from pathlib import Path
import time
from uuid import uuid4

from . import baseline, data, evaluation, fitting, runtime, statistics
from .artifacts import load, lock_config, write


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "audit", "smoke", "baseline", "train", "eval",
                                    "transplant", "benchmark", "diagnose", "campaign", "replay", "summary"))
    p.add_argument("--output", type=Path, required=True, help="Run directory. For replay/summary, an evaluation directory.")
    p.add_argument("--manifest", type=Path, help="Frozen synthetic world file")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--seed", type=int, choices=(17, 42), default=17)
    p.add_argument("--kind", choices=("m1", "m2", "m2-hard"), default="m1")
    p.add_argument("--update", choices=("row", "event"), default="row")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=2, help="Isolated CPU worker processes. 0 runs in-process.")
    p.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--validation-count", type=int, default=4)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--split", choices=("smoke", "dev", "binding", "validation"), default="dev")
    p.add_argument("--worlds", type=int)
    p.add_argument("--family", choices=("mem01", "j01"), default="mem01")
    p.add_argument("--hold", choices=(8, 16, 64, 256, 1000), type=int, default=64)
    p.add_argument("--methods", nargs="+")
    p.add_argument("--noise", choices=("silent", "noise", "task"), default="noise")
    p.add_argument("--diagnostic", choices=("binding", "names", "probes", "retention", "structured", "revision"),
                   default="binding")
    p.add_argument("--inference-grid", nargs="+", type=int, choices=(1, 4, 8, 16, 32, 64), default=[1, 4, 8, 16, 32])
    p.add_argument("--training-grid", nargs="*", type=int, choices=(1, 2, 4, 8), default=[1, 2, 4, 8])
    p.add_argument("--hourly", type=float, help="All-inclusive hourly USD for cost estimates")
    p.add_argument("--until", type=float, help="Absolute Unix work cutoff")
    p.add_argument("--watch", type=Path, help="Status JSON published by the independent billing watchdog")
    p.add_argument("--local-benchmark", type=Path)
    p.add_argument("--extension", choices=("auto", "revision", "diagnose", "none"), default="auto")
    args = p.parse_args()
    if args.batch < 1 or args.workers < 0 or args.hourly is not None and args.hourly <= 0:
        p.error("Invalid batch, worker count, or hourly rate.")
    if args.mode in ("eval", "transplant") or (args.mode == "diagnose" and args.diagnostic not in ("names", "binding")):
        if args.checkpoint is None:
            p.error("This mode needs --checkpoint.")
    if args.mode == "campaign" and (not args.watch or args.precision != "fp32" or args.kind != "m1"):
        p.error("Campaign requires --watch, FP32 and the primary M1 model.")
    if args.mode == "train" and args.checkpoint:
        p.error("Resume training with the same --output directory. --checkpoint is for evaluation.")
    if args.mode == "baseline" and args.methods and not set(args.methods) <= set(evaluation.BASELINES):
        p.error("Choose b0, b2, m0 or m0-auto for a baseline.")
    if args.mode == "smoke" and args.checkpoint:
        p.error("Smoke creates and restores its own checkpoint.")
    return args


def smoke(context, root):
    import torch
    from . import audit, replay
    training = fitting.smoke_update(context, root / "fit")
    write(root / "restart.json", training)
    negative = replay.negative_tests(context.tok)
    write(root / "negative.json", negative)
    numerical = audit.audit(context.engine)
    write(root / "audit.json", numerical)
    if context.engine.device.type == "cuda":
        torch.cuda.empty_cache()
    methods = (*evaluation.BASELINES, *evaluation.candidates(context.kind))
    cases = data.cases(context.manifest, "smoke", 8)
    directory = root / "paired"
    rows = evaluation.evaluate(context, directory, cases, methods)
    if len(rows) != 8 * len(methods):
        raise RuntimeError("Incomplete two-world smoke run.")
    replayed = evaluation.replay_run(context.tok, directory)
    report = dict(worlds=2, hold=8, branches=8, methods=methods, training=training,
                  negative=negative, audit=numerical, replay=replayed,
                  strict_audit_pass=numerical["strict_fp32"] and numerical["passed"])
    write(root / "smoke.json", report)
    return report


def run(context, root):
    args = context.args
    if args.checkpoint:
        context.restore(args.checkpoint)
    if args.mode == "audit":
        from .audit import audit
        result = audit(context.engine)
        write(root / "audit.json", result)
        return result
    if args.mode == "smoke":
        return smoke(context, root)
    if args.mode == "train":
        return fitting.fit(context, root, steps=args.steps, validation_count=args.validation_count)
    if args.mode == "diagnose":
        from .diagnostics import diagnose
        return diagnose(context, root, args.diagnostic)
    if args.mode == "benchmark":
        from .benchmark import run as measure
        return measure(context, root, inference=args.inference_grid, training=args.training_grid)
    if args.mode == "campaign":
        from .campaign import run as campaign
        return campaign(context, root)
    defaults = {"baseline": evaluation.BASELINES, "eval": (context.kind,),
                "transplant": (*evaluation.BASELINES, *evaluation.candidates(context.kind))}
    cases = data.cases(context.manifest, args.split, args.hold, args.family, args.worlds)
    rows = evaluation.evaluate(context, root, cases, args.methods or defaults[args.mode], noise=args.noise)
    return dict(queries=len(rows), summary=str(root / "summary.json"))


def main():
    args = parse()
    root = args.output
    if args.mode == "replay":
        result = evaluation.replay_run(baseline.tokenizer(), root)
        write(root / "replay.json", result)
    elif args.mode == "summary":
        rows = evaluation.results(root)
        if not rows:
            raise ValueError("No completed worlds found.")
        result = statistics.summarize(rows, args.hourly)
        write(root / "statistics.json", result)
    else:
        source = args.manifest or (Path("manifest.json") if Path("manifest.json").is_file()
                                   else root / "manifest.json")
        if not source.is_file() and args.mode != "prepare":
            raise FileNotFoundError("Run prepare first or supply --manifest.")
        manifest = runtime.freeze(source)
        result = dict(sha256=manifest["sha256"], splits={k: len(v) for k, v in manifest["splits"].items()})
        lock_config(root / "manifest.json", manifest)
        if args.mode != "prepare":
            context = runtime.Context(args, manifest)
            try:
                hardware = baseline.hardware(args.device, require_a40=args.mode == "campaign")
                write(root / "hardware.json", hardware)
                result = run(context, root)
            except Exception as exc:
                write(root / "failures" / f"{uuid4().hex}.json",
                      dict(mode=args.mode, time=time.time(), failure=type(exc).__name__, error=str(exc)))
                raise
            finally:
                context.close()
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
