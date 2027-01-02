"""Run a bounded experiment on an already provisioned, independently metered A40."""

from collections import Counter
from copy import copy
import time

from . import audit, benchmark, budget, data, diagnostics, evaluation, fitting, replay, statistics
from .artifacts import Cutoff, load, lock_config, write


def speed_comparison(local, remote):
    if not local or not remote:
        return []
    for field in ("manifest", "model_id", "baseline_id", "kind", "update"):
        if local["config"][field] != remote["config"][field]:
            return []
    for field in ("dtype", "strict_fp32", "attention"):
        if local["config"]["precision"][field] != remote["config"]["precision"][field]:
            return []
    pairs = []
    for trial in remote["inference"]:
        for previous in local["inference"]:
            if trial["status"] != "ok" or previous["status"] != "ok":
                continue
            if any(previous[k] != trial[k] for k in ("batch", "cases", "rows", "repeats")):
                continue
            pairs.append(dict(batch=trial["batch"], local=previous["seconds_per_1000_rows"],
                              a40=trial["seconds_per_1000_rows"],
                              seconds_saved=previous["seconds_per_1000_rows"] - trial["seconds_per_1000_rows"]))
    return pairs


def _startup(context, root):
    from .environment import Session
    case = data.cases(context.manifest, "smoke", 8)[0]
    session = Session(context.tok, case, "b0", root / "sqlite")
    try:
        session.begin()
        reference = data.reference(context.tok, case)
        for row in range(1, session.length + 1):
            t, a = reference[row][1:] if row < len(reference) else [context.tok.eos_token_id] * 2
            session.step(t, a)
        record = session.finish()
    finally:
        session.close()
    if not record["passed"] or not replay.check(context.tok, record):
        raise ValueError("Short SQLite replay failed.")
    write(root / "verification.json", record)
    write(root / "negative.json", replay.negative_tests(context.tok))


def _measure(context, root):
    args = context.args
    path = root / "benchmark.json"
    if path.exists():
        cached = load(path)
        if cached["config"] != context.identity():
            raise ValueError("Benchmark belongs to a different model.")
        return cached
    try:
        return benchmark.run(context, root, inference=args.inference_grid, training=args.training_grid)
    except TimeoutError:
        return load(path) if path.exists() else {}


def _training_cost(root):
    metrics = sorted((root / "steps").glob("*.json"))
    return [load(path)["seconds"] for path in metrics]


def _compare_slots(context, root, steps):
    import torch
    from .neural import Engine
    costs = {"m1": _training_cost(root / "fit")}
    comparisons = {}
    for kind in ("m1", "m2", "m2-hard"):
        experiment = copy(context)
        experiment.kind = kind
        experiment.args = copy(context.args)
        experiment.args.kind = kind
        folder = root / "extension" / kind
        if kind != "m1":
            torch.manual_seed(context.args.seed)
            experiment.engine = Engine(context.engine.model, context.engine.channel, context.tok,
                                       context.engine.device, kind, context.args.update)
            trained = fitting.fit(experiment, folder / "fit", steps=steps,
                                  validation_count=context.args.validation_count)
            costs[kind] = _training_cost(folder / "fit")
            experiment.restore(folder / "fit" / ("best.pt" if trained["best_step"] else "last.pt"))
        comparisons[kind] = diagnostics.revision(experiment, folder, 16)
        common = min(map(len, costs.values()))
        duration = min(sum(times) for times in costs.values())
        measurements = {}
        for name, times in costs.items():
            elapsed = 0
            updates = 0
            for seconds in times:
                if elapsed + seconds > duration:
                    break
                elapsed += seconds
                updates += 1
            measurements[name] = dict(seconds_for_equal_updates=sum(times[:common]),
                                      updates_in_equal_seconds=updates)
        write(root / "extension" / "comparison.json", dict(common_steps=common, seconds=duration,
                                                           measurements=measurements, behavior=comparisons))
    return comparisons


def _extension(context, root, rows, training, allocation, methods):
    args = context.args
    folder = root / "extension"
    if args.extension == "none":
        return "disabled"
    if args.extension == "revision" and allocation["extend"]:
        _compare_slots(context, root, training["step"])
        return "multi_object_revision"
    if args.extension == "auto" and allocation["extend"]:
        for hold, count in ((256, 4), (1000, 2)):
            cases = data.cases(context.manifest, "dev", hold, count=count)
            trials = evaluation.evaluate(context, folder / str(hold), cases, methods)
            if not any(r["full_pass"] and r["should_write"] for r in trials if r["method"] == "m1"):
                break
        return "longer_forward_only"
    novel = [r for r in rows if r["method"] == "b2" and r["group"] == "novel" and r["active"]]
    if any(not r["full_pass"] for r in novel):
        diagnostics.diagnose(context, folder / "names", "names", 12)
        return "name_binding"
    diagnostics.diagnose(context, folder / "probes", "probes", 16)
    diagnostics.diagnose(context, folder / "retention", "retention", 4)
    diagnostics.diagnose(context, folder / "structured", "structured", 4)
    return "writer_retention_reader"


def _confirmation(context, root, costs, methods):
    selection = root / "confirmation.json"
    if not selection.exists():
        remaining = max(0.0, context.cutoff.remaining())
        count = budget.confirmation_count(remaining, costs)
        items = context.manifest["splits"]["confirm"][:count]
        write(selection, dict(manifest=context.manifest["sha256"], model_id=context.model_id,
                              count=count, seeds=[item["seed"] for item in items], methods=list(methods),
                              seconds_per_world=costs, remaining_seconds=remaining))
    plan = load(selection)
    if (plan["model_id"] != context.model_id or plan["manifest"] != context.manifest["sha256"]
            or plan["methods"] != list(methods) or plan["count"] not in (0, 20, 40, 100)):
        raise ValueError("Confirmation registration differs from this run.")
    if plan["count"]:
        cases = data.cases(context.manifest, "confirm", 64, count=plan["count"])
        if plan["seeds"] != [case.seed for case in cases[::4]]:
            raise ValueError("Incorrect confirmation seed order.")
        evaluation.evaluate(context, root / "confirm", cases, methods)
    return plan["count"]


def _paired(context, root, report, methods):
    cases = data.cases(context.manifest, "dev", 64, count=16)
    # The timing pilot is part of the fixed development set, never of confirmation.
    pilot = root / "pilot"
    rows = evaluation.evaluate(context, pilot, cases[:8], methods)
    cost = load(pilot / "summary.json")["seconds"] / 2
    write(root / "cost.json", dict(seconds_per_world=cost, worlds=2, hold=64, methods=methods))
    if context.cutoff.remaining() * .8 < 14 * cost and not (root / "paired" / "summary.json").exists():
        report["development_only"] = "Insufficient measured time for 16 complete worlds."
        return rows
    rows += evaluation.evaluate(context, root / "paired", cases[8:], methods)
    development = statistics.summarize(rows, context.hourly)
    write(root / "summary.json", development)
    report["allocation"] = statistics.allocation(rows)
    report["development"] = development["strata"]["mem01/64/all"]
    write(root / "allocation.json", report["allocation"])
    if report["mechanism_audit_passed"] and report["training"].get("best_step"):
        report["confirmed_worlds"] = _confirmation(context, root, cost, methods)
    return rows


def _conclusions(report, rows):
    if not rows:
        return
    main = [r for r in rows if r["method"] == "m1"]
    errors = Counter(r["first_failure"] or "other" for r in main if not r["full_pass"])
    report["first_failures"] = dict(errors)
    if not report.get("mechanism_audit_passed"):
        report["next"] = "Resolve numerical or isolation failures."
        return
    allocation = report.get("allocation")
    if not allocation:
        report["next"] = "Complete the fixed development set."
        return
    report["migration"] = dict(ab_donor_actions=allocation["ab_followed"],
                               ab_directions=allocation["ab_directions"],
                               ac_directions=report["development"]["methods"]["m1-swap-ac"]["directions"],
                               m1_vs_zero=report["development"]["paired"]["m1"]["vs_zero"])
    report["next"] = ("Test 256-row retention." if allocation["extend"]
                      else "Inspect failures of storage, retention and action readout.")


def run(context, root):
    """Stage deadlines may move earlier on a meter update, never later on restart."""
    args = context.args
    meter = load(args.watch)
    context.hourly = meter["hourly_usd"]
    plan_file = root / "plan.json"
    if not plan_file.exists():
        minutes = int((meter["release_at"] - meter["started_at"]) // 60)
        reserve = meter["release_at"] - meter["work_until"]
        stages = budget.schedule(min(350, minutes), reserve / 2)
        write(plan_file, dict(instance_id=meter["instance_id"], started_at=meter["started_at"],
                              stages=stages, model=context.identity(), extension=args.extension))
    plan = load(plan_file)
    if (plan["instance_id"] != meter["instance_id"] or plan["started_at"] != meter["started_at"]
            or plan["model"] != context.identity() or plan["extension"] != args.extension):
        raise ValueError("The saved plan is for a different contract or configuration.")
    report = dict(formal_g1=statistics.FORMAL_G1, exploratory=True, stages={}, confirmed_worlds=0,
                  seconds_saved_per_1000_rows=[], mechanism_audit_passed=False)
    rows = []

    def stage(name):
        report["stages"][name] = dict(started_at=time.time())
        end = plan["started_at"] + 60 * plan["stages"][name]
        context.cutoff = Cutoff(min(end, args.until) if args.until else end, args.watch)
        write(root / "report.json", report)

    def failure(name, exc):
        report["stages"][name].update(failure=type(exc).__name__, error=str(exc))
        write(root / "failures" / f"{time.time_ns()}.json", report["stages"][name])
        context.workers.call("close", None)

    stage("startup")
    try:
        _startup(context, root)
        stage("audit")
        try:
            numerical = audit.audit(context.engine)
            write(root / "audit.json", numerical)
            report["mechanism_audit_passed"] = bool(numerical["strict_fp32"] and numerical["passed"])
        except (RuntimeError, ValueError) as exc:
            failure("audit", exc)
        speed = _measure(context, root)
        if speed and speed.get("inference_batch") is None:
            report["mechanism_audit_passed"] = False
        if args.local_benchmark:
            report["seconds_saved_per_1000_rows"] = speed_comparison(load(args.local_benchmark), speed)
        context.batch = speed.get("inference_batch") or 1
        args.microbatch = speed.get("microbatch") or 1
        stage("baselines")
        try:
            for family in ("mem01", "j01"):
                cases = data.cases(context.manifest, "dev", 16, family, 16)
                evaluation.evaluate(context, root / "baselines" / family, cases, evaluation.BASELINES)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            failure("baselines", exc)
        stage("train")
        try:
            report["training"] = fitting.fit(context, root / "fit", steps=args.steps,
                                               validation_count=args.validation_count)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            failure("train", exc)
            progress = root / "fit" / "progress.json"
            report["training"] = load(progress) if progress.exists() else {}
        stage("paired")
        path = root / "fit" / ("best.pt" if report["training"].get("best_step") else "last.pt")
        if not path.exists():
            report["next"] = "Inspect the failed training step and validate object binding."
            diagnostics.diagnose(context, root / "names", "names", 12)
            return report
        report["selected_step"] = context.restore(path)
        methods = (*evaluation.BASELINES, *evaluation.candidates("m1"))
        try:
            final_audit = audit.audit(context.engine)
            write(root / "fit" / "audit.json", final_audit)
            report["mechanism_audit_passed"] &= bool(final_audit["passed"] and final_audit["strict_fp32"])
            rows = _paired(context, root, report, methods)
            _conclusions(report, rows)
        except (RuntimeError, ValueError, TimeoutError) as exc:
            failure("paired", exc)
        stage("extension")
        if context.cutoff.remaining() > 0 and args.extension != "none" and rows:
            allocation = report.get("allocation", dict(extend=False))
            if not report["mechanism_audit_passed"]:
                diagnostics.diagnose(context, root / "names", "names", 12)
                report["extension"] = "baseline_names"
            else:
                report["extension"] = _extension(context, root, rows, report["training"], allocation, methods)
    except (RuntimeError, ValueError, TimeoutError) as exc:
        failure(next(reversed(report["stages"])), exc)
    finally:
        current = load(args.watch)
        report.update(finished_at=time.time(), accrued_usd=current["accrued_usd"],
                      cost_as_of=current["updated_at"], release_at=current["release_at"])
        write(root / "report.json", report)
    return report
