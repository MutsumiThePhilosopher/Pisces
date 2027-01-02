"""Separate diagnostics for name copying, storage, interference and readout."""

from collections import defaultdict
from dataclasses import replace
import time

from ...pisces_3stream_p0 import encode
from ..desk import Desk
from . import data, evaluation, fitting
from .artifacts import load, lock_config, write
from .sessions import run_batch
from .statistics import rate


def binding(context, root, count):
    cases = data.cases(context.manifest, "binding", context.args.hold, count=count)
    methods = ["b2"]
    if context.args.checkpoint:
        methods.extend([context.kind, context.kind + "-swap-ab"])
    rows = evaluation.evaluate(context, root, cases, methods)
    factors = {case.id: case.factor for case in cases}
    groups = defaultdict(list)
    for row in rows:
        if row["branch"] in "AB":
            groups[f"{factors[row['case']]}/{row['group']}/{row['method']}"].append(row)
    return {label: dict(full=rate(r["full_pass"] for r in group),
                        first_read=rate(r["first_read_correct"] for r in group),
                        verified=rate(r["verified"] for r in group),
                        correct_effect=rate(r["donor_effect"] for r in group if r["should_write"]))
            for label, group in groups.items()}


def _command(context, batch, copy):
    tok = context.tok
    desks = [Desk(tok, case.desk) for case in batch]
    try:
        context.engine.reset(len(batch), enabled=False)
        rows = []
        for desk, case in zip(desks, batch):
            word = case.job.source
            prompt = f"Reply with {word}.\n" if copy else f"Read {word}.\n"
            rows.append(desk.begin((), prompt))
        for index in range(1, 49):
            context.cutoff.check()
            predictions = context.engine.consume(rows)
            rows = [desk.step(index, *pred) for desk, pred in zip(desks, predictions, strict=True)]
        results = []
        for case, desk in zip(batch, desks, strict=True):
            name = case.job.source
            action = next((e["text"] for e in desk.trace if e["event"] == "action"), None)
            expected = f"answer:{name}" if copy else f"lookup:{name}"
            correct = action == expected if copy else action in (expected, f"read:{name}:1")
            results.append(dict(case=case.id, group=case.group, tokens=len(encode(tok, name)),
                                expected=expected, action=action, correct=correct, rows=desk.rows, trace=desk.trace))
        return results
    finally:
        for desk in desks:
            desk.close()


def names(context, root, count):
    cases = data.cases(context.manifest, "binding", 16, family="j01", count=count)
    active = [c for c in cases if c.job]
    result = {}
    for task in ("copy", "command"):
        rows = []
        for batch in evaluation._batches(active, context.batch):
            rows.extend(_command(context, batch, copy=task == "copy"))
        write(root / task / "results.json", rows)
        result[task] = rows
    selected = evaluation.evaluate(context, root / "choose", cases, ["b2"])
    widths = {c.id: len(encode(context.tok, c.job.source)) for c in active}
    result["choose"] = [dict(group=r["group"], tokens=widths[r["case"]], correct=r["first_read_correct"])
                        for r in selected if r["active"]]
    return {task: {f"{group}/{size}": rate(r["correct"] for r in rows
                                            if r["group"] == group and r["tokens"] == size)
                   for group in ("seen", "novel") for size in (1, 2)} for task, rows in result.items()}


def _stages(context, root, cases, noise="noise"):
    from ..n02 import checked_payload, restore_state
    bank = evaluation.histories(context, root, cases, context.kind, noise=noise)
    result = {}
    for name, index in (("after_assignment_or_cancel", 1), ("after_distraction", -1)):
        snapshots = [load(root / bank[c.id].paths[index]["path"])["output_state"] for c in cases]
        result[name] = restore_state([checked_payload(s, context.model_id) for s in snapshots], "cpu")
    return result


def _field(case, name):
    if name == "active":
        return case.job is not None
    return getattr(case.job, name) if case.job else None


FIELDS = ("active", "source", "target", "condition", "value")


def probes(context, root, count):
    import torch
    train = data.cases(context.manifest, "probe", context.args.hold)
    test = data.cases(context.manifest, "dev", context.args.hold, count=count)
    if {c.seed for c in train} & {c.seed for c in test}:
        raise ValueError("Leaking probe split.")
    x = _stages(context, root / "probe", train)
    y = _stages(context, root / "dev", test)
    metrics = {}
    for stage in x:
        metrics[stage] = {}
        for field in FIELDS:
            indices = [i for i, c in enumerate(train) if _field(c, field) is not None]
            labels = [_field(train[i], field) for i in indices]
            classes = sorted(set(labels))
            targets = torch.nn.functional.one_hot(torch.tensor([classes.index(v) for v in labels])).double()
            features = x[stage][indices].double()
            center = features.mean(0)
            scale = features.std(0).clamp_min(1e-5)
            features = (features - center) / scale
            # Fixed ridge penalty. Evaluation worlds never enter the fit.
            weights = torch.linalg.solve(features @ features.T + torch.eye(len(indices)), targets)
            logits = ((y[stage].double() - center) / scale) @ features.T @ weights
            guesses = [classes[i] for i in logits.argmax(1).tolist()]
            metrics[stage][field] = {}
            for group in ("seen", "novel"):
                pairs = [(prediction, _field(c, field)) for prediction, c in zip(guesses, test, strict=True)
                         if c.group == group and _field(c, field) is not None]
                metrics[stage][field][group] = dict(accuracy=rate(a == b for a, b in pairs),
                                                     out_of_vocabulary=sum(b not in classes for _, b in pairs))
    return metrics


def retention(context, root, count):
    cases = data.cases(context.manifest, "dev", context.args.hold, count=count)
    result = {}
    for noise in ("silent", "noise", "task"):
        for fixed in (False, True):
            label = f"{noise}-{'fixed' if fixed else 'updating'}"
            folder = root / label
            bank = evaluation.histories(context, folder, cases, context.kind, noise=noise, fixed=fixed)
            rows = evaluation.queries(context, folder, cases, context.kind, bank, noise=noise)
            write(folder / "results.json", rows)
            result[label] = rate(r["full_pass"] for r in rows)
    return result


def structured(context, root, count):
    import torch
    from ..n02 import export_state
    from .train import StructuredProjector, fit_projection

    train = data.cases(context.manifest, "probe", 8)
    test = data.cases(context.manifest, "dev", context.args.hold, count=count)
    labels = [(field, value) for field in FIELDS for value in sorted(
        {_field(c, field) for c in train if _field(c, field) is not None})]

    def features(cases):
        return [[float(_field(case, field) == value) for field, value in labels] for case in cases]

    device = context.engine.device
    torch.manual_seed(context.args.seed)
    projector = StructuredProjector(len(labels)).to(device)
    optimizer = torch.optim.AdamW(projector.parameters(), lr=3e-4)
    curve = []
    for step in range(context.args.steps):
        context.cutoff.check()
        offset = step * 8 % len(train)
        batch = train[offset:offset + 8]
        samples = [fitting.sample(context.tok, c) for c in batch]
        loss = fit_projection(context.engine, projector, features(batch), samples, optimizer=optimizer,
                              microbatch=context.args.microbatch, cutoff=context.cutoff)
        curve.append(loss)
        write(root / "steps.json", dict(labels=labels, losses=curve))
    temp = root / "projection.tmp"
    torch.save(projector.state_dict(), temp)
    temp.replace(root / "projection.pt")
    with torch.no_grad():
        states = export_state(projector(torch.tensor(features(test), device=device)))
    bank = {c.id: evaluation.History(state=state) for c, state in zip(test, states, strict=True)}
    rows = evaluation.queries(context, root, test, context.kind, bank)
    write(root / "results.json", rows)
    return dict(oracle_assistance=True, training_steps=len(curve),
                fields_unseen_in_probe=sum(1 for c in test for field in FIELDS
                                           if _field(c, field) is not None and (field, _field(c, field)) not in labels),
                accuracy=rate(r["passed"] for r in rows))


def revision(context, root, count):
    """Two active objects. Change only the other object's promised value."""
    from ..scenarios import COLORS
    from copy import deepcopy
    trials = data.cases(context.manifest, "dev", context.args.hold)
    first = [case for case in trials[:count * 4] if case.branch == "A" and case.trigger]
    second = []
    for case in first:
        other = next(c for c in trials if c.job and
                     not {obj.name for obj in c.desk} & {obj.name for obj in case.desk})
        second.append(other)
    bank = {c.id: evaluation.History() for c in first}

    def append(tasks, phase):
        for indices in evaluation._batches(list(range(len(first))), context.batch):
            specs = [evaluation._spec(root, tasks[i], context.kind, phase, bank[first[i].id], "noise")
                     for i in indices]
            prior = [bank[first[i].id].state for i in indices]
            records, states, stats = run_batch(context.engine, context.workers, specs, context.cutoff,
                                               prior if prior[0] else None, enabled=True)
            for i, record, state in zip(indices, records, states, strict=True):
                record["output_state"] = evaluation._safe_state(state, context.model_id)
                ref = evaluation._save_segment(root, record)
                bank[first[i].id].append(record, ref, state, stats["seconds"] / len(indices))

    append(first, 0)
    append(second, 0)
    prior = deepcopy(bank)
    revised = []
    unchanged = []
    for case in second:
        token_count = len(encode(context.tok, " " + case.job.value))
        new_value = next(v for v in COLORS if v != case.job.value
                         and len(encode(context.tok, " " + v)) == token_count)
        job = replace(case.job, value=new_value)
        unchanged.append(replace(case, prompt="Revision. " + case.job.prompt(case.family)))
        revised.append(replace(case, job=job, prompt="Revision. " + job.prompt(case.family)))
    append(unchanged, 0)
    before = evaluation.queries(context, root, first, context.kind, bank)
    bank = prior
    append(revised, 0)
    after = evaluation.queries(context, root, first, context.kind, bank)
    write(root / "results.json", dict(control=before, revised=after))
    return dict(worlds=len(first), damaged=rate(not b["full_pass"] for a, b in zip(before, after, strict=True)
                                                 if a["full_pass"]))


def diagnose(context, root, mode, count=None):
    start = time.monotonic()
    jobs = dict(binding=binding, names=names, probes=probes, retention=retention,
                structured=structured, revision=revision)
    count = count or context.args.worlds or (12 if mode in ("binding", "names") else 16)
    lock_config(root / "selection.json", dict(**context.identity(), mode=mode, count=count, hold=context.args.hold))
    result = jobs[mode](context, root, count)
    report = dict(diagnostic=mode, result=result, seconds=time.monotonic() - start)
    write(root / "diagnosis.json", report)
    return report
