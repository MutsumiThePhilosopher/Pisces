"""Pair the shared frozen worlds and test each link with fixed opportunity.

Run from contrib/pisces-h01 using python -m experiments.three_line_integration.frozen_ablations.
The output is an offline factorial analysis, alongside separate native effect regressions.
"""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean

from experiments.cd import activity, attention


FROZEN_MANIFEST = "9a7d5cd7c094738c270f19521fdc646de3f9dd58ef0f46d69233321c8be60ce9"
PA_ARMS = ("experience", "fixed", "swapped", "unrelated", "experience_off")


def load(path, fields):
    raw = path.read_bytes()
    records = [json.loads(line) for line in raw.splitlines()]
    result = {tuple(row[key] for key in fields): row for row in records}
    if len(result) != len(records):
        raise ValueError(f"Duplicate input key in {path.name}")
    return raw, result


def frozen_inputs(root):
    raw = (root / "fixtures" / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != FROZEN_MANIFEST:
        raise ValueError("Use the shared v1 frozen world manifest")
    manifest = json.loads(raw)
    cases = {}
    for name, field in (("pa-inputs", "world"), ("pa-evaluator", "world"),
                        ("sg-environment", "id"), ("sg-evaluator", "id")):
        filename = name + ".jsonl"
        data, records = load(root / "fixtures" / filename, (field,))
        expected = manifest["files"][filename]
        if len(records) != expected["rows"] or sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Frozen input changed: {filename}")
        cases[name] = records
    if cases["pa-inputs"].keys() != cases["pa-evaluator"].keys():
        raise ValueError("PA input and independent evaluator world IDs differ")
    if cases["sg-environment"].keys() != cases["sg-evaluator"].keys():
        raise ValueError("SG environment and independent evaluator world IDs differ")
    return cases


def run_pa(cases, archive):
    rows = []
    for key, world in cases["pa-inputs"].items():
        outcomes = cases["pa-evaluator"][key]["relevant_features_by_life"]
        for life in (0, 1):
            histories = {"experience": world["histories"][life], "swapped": world["histories"][1 - life],
                         "unrelated": world["unrelated_history"]}
            for arm in PA_ARMS:
                decision = attention.choose(world["cards"], histories.get(arm, ()), arm, world["random_scores"])
                chosen = next(card for card in world["cards"] if card["id"] == decision["winner"])
                utility = int(chosen["feature"] == outcomes[life])
                expected = archive[(*key, life, arm)]
                if decision != expected["decision"] or utility != expected["utility"]:
                    raise ValueError(f"PA reference outcome changed for {key}/{life}/{arm}")
                rows.append(dict(world=key[0], stratum=world["context"], life=life, arm=arm,
                                 choice=chosen["id"], utility=utility))
    return rows


def evaluate_reads(reads, revision, *, frozen=False):
    """Recompute a posterior from released readings without another acquisition policy."""
    posterior, closure, reopenings = .5, None, 0
    evidence = set()
    trace = []
    for tick, reading in enumerate(reads):
        if tick == 8 and revision is not None:
            if closure is not None and closure != revision.outcome:
                reopenings += 1
            closure = None
            posterior = .5 if frozen else activity.update(.5, revision)
            evidence = {revision.id}
        if reading is not None and reading.outcome is not None and reading.id not in evidence:
            evidence.add(reading.id)
            if not frozen:
                posterior = activity.update(posterior, reading)
        if len(evidence) >= 2 and abs(posterior - .5) >= .45:
            closure = posterior > .5
        trace.append(dict(tick=tick, read=asdict(reading) if reading else None,
                          evidence_count=len(evidence), p_present=posterior, closure=closure))
    return dict(p_present=posterior, closure=closure, reopenings=reopenings,
                cost=sum(reading is not None for reading in reads),
                unknown=sum(reading is not None and reading.outcome is None for reading in reads),
                waits=sum(reading is None for reading in reads), trace=trace)


def run_sg(cases, archive):
    rows = []
    for key, world in cases["sg-environment"].items():
        tape = tuple({source: activity.Reading(**reading) for source, reading in tick.items()}
                     for tick in world["measurements"])
        revision = activity.Reading(**world["revision"]) if world["revision"] else None
        policy = activity.Scenario(key[0], world["target"], "withheld", world["reliability"],
                                   tape, revision, None, ())
        adaptive = activity.run_arm(policy, "h02")
        fixed = activity.run_arm(policy, "fixed")
        seen = [activity.Reading(**row["read"]) if row["read"] else None for row in adaptive["trace"]]
        if evaluate_reads(seen, revision) != adaptive:
            raise ValueError(f"Observation replay disagrees with the frozen policy in {key}")
        # Use exactly the adaptive reading times and number of opportunities.
        # The fixed instrument order itself is independent of answers.
        yoked = [tick[activity.INSTRUMENTS[i % len(activity.INSTRUMENTS)]] if seen[i] else None
                 for i, tick in enumerate(tape)]
        outcomes = dict(h02=adaptive, fixed=fixed, fixed_yoked=evaluate_reads(yoked, revision),
                        same_information_frozen=evaluate_reads(seen, revision, frozen=True))
        evaluator = cases["sg-evaluator"][key]
        signal = replace(policy, condition=world["condition"], measurements=(), revision=None,
                         truth=evaluator["truth"], future=tuple(evaluator["future"]))
        for arm, result in outcomes.items():
            score = activity.score(signal, result)
            if arm != "fixed_yoked":
                expected = archive[(*key, arm)]
                for name, value in score.items():
                    if expected["score"][name] != value:
                        raise ValueError(f"SG reference score changed in {key}/{arm}/{name}")
                if expected["trace"] != result["trace"]:
                    raise ValueError(f"SG reference trajectory changed in {key}/{arm}")
            rows.append(dict(world=key[0], stratum=world["condition"], target=world["target"],
                             arm=arm, **result, score=score))
        if not (outcomes["fixed_yoked"]["cost"] == outcomes["same_information_frozen"]["cost"] == adaptive["cost"]):
            raise ValueError(f"Acquisition budgets differ in paired controls for {key}")
    return rows


def world_contrast(rows, metric, arm, control):
    """Bootstrap paired worlds within each frozen stratum. PA lives stay together."""
    cells = defaultdict(list)
    for row in rows:
        if row["arm"] in (arm, control):
            cells[(row["stratum"], row["world"], row["arm"])].append(metric(row))
    groups = defaultdict(list)
    for stratum, world, treatment in cells:
        if treatment == arm:
            groups[stratum].append(mean(cells[(stratum, world, arm)]) - mean(cells[(stratum, world, control)]))
    all_deltas = [delta for values in groups.values() for delta in values]
    rng = Random(251225)
    draws = sorted(mean(delta for values in groups.values() for delta in rng.choices(values, k=len(values)))
                   for _ in range(5000))
    lower, upper = draws[125], draws[4874]
    return dict(treatment=arm, control=control, mean=mean(all_deltas), ci95=[lower, upper],
                positive=sum(delta > 0 for delta in all_deltas), negative=sum(delta < 0 for delta in all_deltas),
                tied=sum(delta == 0 for delta in all_deltas),
                by_stratum={key: dict(worlds=len(values), mean=mean(values)) for key, values in groups.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Shared package's extracted pa-sg directory")
    parser.add_argument("output", type=Path, help="Fresh result directory")
    args = parser.parse_args()
    cases = frozen_inputs(args.package)
    _, decisions = load(args.package / "expected" / "decisions.jsonl", ("world", "life", "arm"))
    _, activities = load(args.package / "expected" / "activities.jsonl", ("world", "arm"))
    pa = run_pa(cases, decisions)
    sg = run_sg(cases, activities)
    result = {
        "scope": "offline paired ablations on the integration rehearsal source",
        "fixture_manifest_sha256": FROZEN_MANIFEST,
        "worlds": {"pa": len(cases["pa-inputs"]), "sg": len(cases["sg-environment"])},
        "pa_relevant_choice": [world_contrast(pa, lambda row: row["utility"], "experience", control)
                               for control in PA_ARMS if control != "experience"],
        "sg_brier_difference": [world_contrast(sg, lambda row: row["score"]["brier"], "h02", control)
                                for control in ("fixed", "fixed_yoked", "same_information_frozen")],
        "sg_correct_closure_difference": [
            world_contrast(sg, lambda row: row["score"]["strict_correct_closure"], "h02", "fixed_yoked")
        ],
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, batch in (("attention.jsonl", pa), ("activity.jsonl", sg)):
        with (args.output / name).open("x") as stream:
            for row in batch:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
