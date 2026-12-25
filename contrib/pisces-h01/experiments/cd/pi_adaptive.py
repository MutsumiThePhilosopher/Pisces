"""Prequential mixture comparison with fresh paired evaluation worlds."""
import argparse
import gzip
import json
from math import fsum
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic, process_time

from .experiment import BOOTSTRAPS, COST, metrics
from .predictive import BASELINES, ChangePoint, Simple
from .world import FAMILIES, TARGETS, pairs


DEV = (41957,)
CONFIRM = (10193, 17431, 24443, 35023, 48271, 59557, 71843, 88729)
COMPARATORS = (*BASELINES, "change_point", "uniform_blend")
ARMS = (*COMPARATORS, "adaptive_blend", "frozen")


class Blend:
    def __init__(self, *, adapt):
        self.models = (Simple("current_only"), Simple("beta_count"), ChangePoint())
        self.weights = [1 / len(self.models)] * len(self.models)
        self.adapt = adapt

    def forecast(self):
        return fsum(w * m.forecast() for w, m in zip(self.weights, self.models))

    def observe(self, outcome):
        if self.adapt:
            forecasts = [m.forecast() for m in self.models]
            posterior = [w * (p if outcome else 1 - p) for w, p in zip(self.weights, forecasts)]
            mass = fsum(posterior)
            self.weights = [w / mass for w in posterior]
        for model in self.models:
            model.observe(outcome)


def model_for(arm):
    if arm in BASELINES:
        return Simple(arm)
    if arm == "change_point":
        return ChangePoint()
    return Blend(adapt=arm != "uniform_blend")


def evaluate(world, life, arm):
    model = model_for(arm)
    updates = 0
    for feedback in world.histories[life]:
        if feedback is not None:
            model.observe(feedback)
            updates += 1
    for tick, feedbacks in enumerate(world.episodes):
        p = model.forecast()
        actual = feedbacks[life]
        yield dict(prediction=dict(id=f"{world.id}/{life}/{arm}/{tick}", target=world.target,
                                   registered_tick=tick * 2, covered_updates=updates, p_yes=p),
                   selected=p >= COST,
                   settlement=dict(tick=tick * 2 + 1, actual=actual,
                                   status="expired_unobserved" if actual is None else "observed"))
        if actual is not None and arm != "frozen":
            model.observe(actual)
            updates += 1


def interval(differences):
    rng = Random(611327)
    tail = .05 / (2 * len(COMPARATORS))
    boot = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(BOOTSTRAPS))
    return dict(mean=mean(differences), lower=boot[int(tail * BOOTSTRAPS)],
                upper=boot[int((1 - tail) * BOOTSTRAPS)])


def run(seeds, trace):
    units = {target: [] for target in TARGETS}
    all_rows = {target: {arm: [] for arm in ARMS} for target in TARGETS}
    for world in pairs(seeds):
        scores = {}
        for arm in ARMS:
            rows = list(evaluate(world, 0, arm)) + list(evaluate(world, 1, arm))
            scores[arm] = metrics(rows)["brier"]
            all_rows[world.target][arm].extend(rows)
            for row in rows:
                trace.write((json.dumps(dict(world=world.id, family=world.family, arm=arm, **row)) + "\n").encode())
        units[world.target].append((world.family, scores))
    targets = {}
    for target, estimates in units.items():
        aggregate = {arm: metrics(rows) for arm, rows in all_rows[target].items()}
        for arm in ARMS:
            aggregate[arm]["paired_world_brier"] = mean(scores[arm] for _, scores in estimates)
        effects = {arm: interval([scores[arm] - scores["adaptive_blend"] for _, scores in estimates])
                   for arm in COMPARATORS}
        targets[target] = dict(pairs=len(estimates), arms=aggregate, paired_brier_gain=effects,
                               by_family={family: {arm: mean(scores[arm] for k, scores in estimates if k == family)
                                                   for arm in ARMS} for family in FAMILIES},
                               primary_gate=all(effect["lower"] > 0 for effect in effects.values()))
    return dict(schema="pisces.cd.predictive-mixture/1", seeds=seeds, independent_unit="complete_two_life_world",
                targets=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "confirm"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wall, cpu = monotonic(), process_time()
    seeds = DEV if args.split == "dev" else CONFIRM
    with (args.out / "predictions.jsonl.gz").open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as traces:
            report = run(seeds, traces)
    report["resources"] = dict(wall_seconds=monotonic() - wall, process_cpu_seconds=process_time() - cpu,
                               provider_calls=0)
    with (args.out / "summary.json").open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
