"""Bounded offline consolidation over already experienced, authorized sources."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic, process_time

from pisces_h01.continuity.cognition_motivation import MotivationState, Resources, Wander, nominate

from .experiment import interval
from .predictive import Simple
from .world import TARGETS


SEEDS = (29137, 32143, 49223)
ARMS = ("self_directed", "fixed_balanced", "chronological", "random", "same_information_frozen", "rest")
CONTEXTS = ("ordinary", "stress")
BUDGET = 6


@dataclass(frozen=True)
class Episode:
    id: str
    context: str
    source: str
    available: bool
    outcome: bool | None


def make_world(target, seed, index):
    key = f"{target}/{seed}/{index}"
    rng = Random(key)
    odds = (.8, .2) if rng.random() >= .5 else (.2, .8)
    if index % 4 == 0:
        odds = (.5, .5)
    rates = dict(zip(CONTEXTS, odds))
    buffer = {}
    for n in range(16):
        context = CONTEXTS[rng.randrange(2)]
        source = "measured" if rng.random() < .75 else "reported"
        visible = rng.random() >= .1
        outcome = rng.random() < rates[context] if rng.random() >= .2 else None
        entry = Episode(f"{key}/old/{n:02d}", context, source, visible, outcome)
        buffer[entry.id] = entry
    test = [(context, rng.random() < rates[context]) for context in CONTEXTS for _ in range(6)]
    return key, buffer, test


def replay(buffer, arm, key):
    rng = Random(key)
    models = {c: Simple("beta_count") for c in CONTEXTS}
    available = [record for record in buffer.values() if record.available]
    allowed = frozenset(("idle", *(record.id for record in available)))
    reads = []
    for step in range(min(BUDGET, len(available))):
        if arm == "rest":
            break
        if arm == "self_directed":
            # History metadata is visible. Outcomes only enter after the H02
            # proposal chooses an available and source-grounded episode.
            less_known = sorted(CONTEXTS, key=lambda c: (models[c].n, c))
            pool = sorted((r for r in available if r.source == "measured"),
                          key=lambda r: (less_known.index(r.context), r.id))
            if not pool:
                break
            desired = pool[0]
            choice, = nominate(Resources("synthetic", step, BUDGET - step, 0, allowed), MotivationState(),
                               wanders=(Wander(desired.id, "synthetic", "idle-replay", 1., (desired.id, "idle")),))
            if choice.kind != "wander":
                raise AssertionError("grounded replay candidate unavailable")
            episode = buffer[choice.id]
        elif arm == "fixed_balanced":
            desired = CONTEXTS[step % len(CONTEXTS)]
            episode = min(available, key=lambda r: (r.context != desired, r.source != "measured", r.id))
        elif arm == "chronological":
            episode = available[0]
        elif arm == "random":
            episode = rng.choice(available)
        available.remove(episode)
        reads.append(episode.id)
        if episode.source == "measured" and episode.outcome is not None:
            models[episode.context].observe(episode.outcome)
    return reads, {context: model.forecast() for context, model in models.items()}


def run(traces):
    result = {}
    for target in TARGETS:
        worlds = []
        for seed in SEEDS:
            for index in range(8):
                key, buffer, test = make_world(target, seed, index)
                trials = {arm: replay(buffer, arm, key) for arm in ARMS if arm != "same_information_frozen"}
                trials["same_information_frozen"] = (trials["self_directed"][0], dict.fromkeys(CONTEXTS, .5))
                rows = {}
                for arm, (reads, probs) in trials.items():
                    if any(not buffer[ref].available for ref in reads) or len(set(reads)) != len(reads):
                        raise AssertionError("withdrawn or repeated replay")
                    error = [(probs[c] - observed) ** 2 for c, observed in test]
                    row = dict(brier=mean(error), later_brier=mean(error[4:6] + error[10:12]), cost=len(reads),
                               covered=sum(buffer[ref].source == "measured" and buffer[ref].outcome is not None
                                           for ref in reads))
                    rows[arm] = row
                    traces.write(json.dumps(dict(world=key, arm=arm, reads=reads, probabilities=probs, **row)) + "\n")
                worlds.append(rows)
        result[target] = dict(worlds=len(worlds),
                              arm={arm: {metric: mean(w[arm][metric] for w in worlds) for metric in worlds[0][arm]}
                                   for arm in ARMS},
                              paired_brier_gain={arm: interval([w[arm]["brier"] - w["self_directed"]["brier"] for w in worlds])
                                                 for arm in ARMS if arm != "self_directed"})
    return dict(schema="pisces.cd.consolidation/1", seeds=SEEDS, targets=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wall, cpu = monotonic(), process_time()
    with (args.out / "replays.jsonl").open("x") as traces:
        report = run(traces)
    report["resources"] = dict(wall_seconds=monotonic() - wall, process_cpu_seconds=process_time() - cpu,
                               provider_calls=0)
    with (args.out / "summary.json").open("x") as summary:
        json.dump(report, summary, indent=2, sort_keys=True)
        summary.write("\n")


if __name__ == "__main__":
    main()
