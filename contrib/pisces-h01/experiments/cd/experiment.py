"""PI-01 evaluator. Run from contrib/pisces-h01 with python -m experiments.cd.experiment."""
import argparse
from dataclasses import asdict, dataclass
import gzip
from io import TextIOWrapper
import json
from math import log
from pathlib import Path
from random import Random
from statistics import mean
import time

from .predictive import BASELINES, ChangePoint, Simple
from .world import CONFIRM_SEEDS, DEV_SEEDS, SCHEMA, TARGETS, pairs


ARMS = (*BASELINES, "change_point", "frozen", "swapped", "unrelated", "empty")
COST = .62
BOOTSTRAPS = 10_000
TAIL = .05 / (2 * len(BASELINES))


@dataclass(frozen=True)
class Prediction:
    id: str
    target: str
    registered_tick: int
    deadline_tick: int
    covered_updates: int
    p_yes: float


def evaluate(world, arm, life):
    learner = Simple(arm) if arm in BASELINES else ChangePoint()
    history = world.histories[life]
    if arm == "swapped":
        history = world.histories[1 - life]
    elif arm == "unrelated":
        history = world.unrelated
    elif arm == "empty":
        history = ()
    n = 0
    for observed in history:
        if observed is not None:
            learner.observe(observed)
            n += 1
    result = []
    for tick, observations in enumerate(world.episodes):
        prediction = Prediction(f"{world.id}/{life}/{arm}/{tick}", world.target,
                                2 * tick, 2 * tick + 1, n, learner.forecast())
        # Selection can only see the registered prediction. The scorer
        # subsequently sees the environment's independent diagnostic channel.
        selected = prediction.p_yes >= COST
        actual = observations[life]
        status = "expired_unobserved" if actual is None else "observed"
        result.append(dict(prediction=asdict(prediction), selected=selected,
                           settlement=dict(status=status, actual=actual, tick=2 * tick + 1)))
        if actual is not None and arm != "frozen":
            learner.observe(actual)
            n += 1
    return result


def metrics(rows):
    scored = [r for r in rows if r["settlement"]["status"] == "observed"]
    values = [(r["prediction"]["p_yes"], r["settlement"]["actual"], r["selected"]) for r in scored]
    bins = [[] for _ in range(5)]
    for p, y, _ in values:
        bins[min(int(p * 5), 4)].append((p, y))
    calibration = [{"n": len(b), "forecast": mean(p for p, _ in b), "observed": mean(y for _, y in b)}
                   if b else {"n": 0, "forecast": None, "observed": None} for b in bins]
    return dict(brier=mean((p - y) ** 2 for p, y, _ in values) if values else None,
                nll=mean(-log(p if y else 1 - p) for p, y, _ in values) if values else None,
                coverage=len(scored) / len(rows), calibration=calibration,
                utility=mean(y - COST if selected else 0. for _, y, selected in values) if values else None)


def interval(deltas):
    rng = Random(7221)
    boot = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(BOOTSTRAPS))
    return dict(mean=mean(deltas), lower=boot[int(TAIL * BOOTSTRAPS)],
                upper=boot[int((1 - TAIL) * BOOTSTRAPS)])


def first_gap(traces, arm):
    return traces[arm][0][0]["prediction"]["p_yes"] - traces[arm][1][0]["prediction"]["p_yes"]


def run(seeds, trace_file):
    units = {target: [] for target in TARGETS}
    aggregates = {target: {arm: [] for arm in ARMS} for target in TARGETS}
    for world in pairs(seeds):
        traces = {arm: [evaluate(world, arm, life) for life in (0, 1)] for arm in ARMS}
        scores = {}
        for arm, lives in traces.items():
            rows = [*lives[0], *lives[1]]
            scores[arm] = metrics(rows)["brier"]
            aggregates[world.target][arm].extend(rows)
            for entry in rows:
                trace_file.write(json.dumps(dict(world=world.id, family=world.family, arm=arm, **entry)) + "\n")
        after_change = {}
        for arm in ("change_point", "frozen"):
            recent = [r for life in traces[arm] for t, r in enumerate(life)
                      if any(s <= t < s + 8 for s in world.switches)]
            if recent:
                after_change[arm] = metrics(recent)["brier"]
        a = first_gap(traces, "change_point")
        swapped = first_gap(traces, "swapped")
        if abs(a + swapped) > 1e-12 or first_gap(traces, "empty") != 0:
            raise AssertionError("PI-01 history controls failed")
        units[world.target].append(dict(scores=scores, family=world.family,
                                       initial_gap=abs(a), after_change=after_change))
    summary = {}
    for target, entries in units.items():
        report = {arm: metrics(rows) for arm, rows in aggregates[target].items()}
        for arm in ARMS:
            report[arm]["paired_world_brier"] = mean(e["scores"][arm] for e in entries)
        point = "change_point"
        compared = {base: interval([e["scores"][base] - e["scores"][point] for e in entries])
                    for base in BASELINES}
        shifts = [e["after_change"] for e in entries if e["after_change"]]
        summary[target] = dict(pairs=len(entries), arms=report,
                               strongest_baseline=min(BASELINES, key=lambda k: report[k]["paired_world_brier"]),
                               paired_brier_gain=compared,
                               by_family={family: {arm: mean(e["scores"][arm] for e in entries if e["family"] == family)
                                                   for arm in ARMS} for family in sorted({e["family"] for e in entries})},
                               mean_abs_initial_history_gap=mean(e["initial_gap"] for e in entries),
                               after_switch_brier={arm: mean(e[arm] for e in shifts) for arm in (point, "frozen")},
                               synthetic_primary_gate=all(x["lower"] > 0 for x in compared.values()))
    return dict(schema=SCHEMA, seeds=seeds, independent_unit="complete_two_life_world", targets=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "confirm"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    cpu = time.process_time()
    seeds = DEV_SEEDS if args.split == "dev" else CONFIRM_SEEDS
    with (args.out / "predictions.jsonl.gz").open("xb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with TextIOWrapper(compressed, encoding="utf-8") as traces:
                result = run(seeds, traces)
    result["resources"] = dict(wall_seconds=time.monotonic() - started,
                               process_cpu_seconds=time.process_time() - cpu, provider_calls=0)
    with (args.out / "summary.json").open("x") as summary:
        json.dump(result, summary, indent=2, sort_keys=True)
        summary.write("\n")


if __name__ == "__main__":
    main()
