"""SG-01 first synthetic activity and post-activity prediction test."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic, process_time

from pisces_h01.continuity import cognition_motivation as motivation

from .experiment import interval
from .world import TARGETS


SEEDS = (17011, 18013, 21023)
ARMS = ("h02", "fixed", "random", "frozen", "same_information_frozen")
CONDITIONS = ("stable", "noise", "unreachable", "reversal")
INSTRUMENTS = ("a", "b", "c")
TICKS = 12


@dataclass(frozen=True)
class Reading:
    id: str
    source: str
    outcome: bool | None
    likelihood: float


@dataclass(frozen=True)
class Scenario:
    id: str
    target: str
    condition: str
    reliability: dict[str, float]
    measurements: tuple[dict[str, Reading], ...]
    revision: Reading | None
    truth: bool
    future: tuple[bool, ...]


def scenarios():
    for target in TARGETS:
        for seed in SEEDS:
            for number in range(8):
                identifier = f"{target}/{seed}/{number}"
                rng = Random(identifier)
                condition = CONDITIONS[number % len(CONDITIONS)]
                initial = rng.choice((True, False))
                reliability = dict(zip(INSTRUMENTS, rng.sample([.9, .7, .5], 3)))
                if condition == "noise":
                    reliability = dict.fromkeys(INSTRUMENTS, .5)
                changed = condition == "reversal"
                truth = not initial if changed else initial
                measurements = []
                for tick in range(TICKS):
                    actual = initial if tick < 8 else truth
                    rows = {}
                    for source, probability in reliability.items():
                        covered = rng.random() >= .1 and (condition != "unreachable" or tick >= 5)
                        match = rng.random() < probability
                        observed = (actual if match else not actual) if covered else None
                        rows[source] = Reading(f"{identifier}/{tick}/{source}", source, observed, probability)
                    measurements.append(rows)
                revision = Reading(f"{identifier}/revision", "independent_witness", truth, .999) if changed else None
                future = tuple(truth if rng.random() < .85 else not truth for _ in range(4))
                yield Scenario(identifier, target, condition, reliability, tuple(measurements), revision, truth, future)


def update(p, reading):
    if reading.outcome is None:
        return p
    q = reading.likelihood if reading.outcome else 1 - reading.likelihood
    return p * q / (p * q + (1 - p) * (1 - q))


def proposal(state, p, deadline, tick, remaining, reliability):
    expected = (motivation.Hypothesis("present", p, ("current-context",)),
                motivation.Hypothesis("absent", 1 - p, ("current-context",)))
    # A new authorized sampling occasion has a distinct source coordinate.
    probes = tuple(motivation.Probe(f"{src}-{tick}", "synthetic", "observed-anomaly",
                                   (("present", q), ("absent", 1 - q)), 1., (src,))
                   for src, q in reliability.items())
    resources = motivation.Resources("synthetic", tick * 60, remaining, 0,
                                     frozenset(("current-context", *reliability)), idle=tick < deadline)
    return motivation.propose(resources, state, expected, probes)


def run_arm(world, arm):
    rng = Random(f"{world.id}/selection")
    state = motivation.MotivationState()
    p = .5
    evidence = {}
    activities = []
    reopenings = 0
    settled = None
    cost = 0
    for tick, measures in enumerate(world.measurements):
        if tick == 8 and world.revision is not None:
            if settled is not None and settled != world.revision.outcome:
                reopenings += 1
            settled = None
            # Known environment revision starts a new regime; old samples
            # stay in the trace but cannot dominate the fresh one.
            p = update(.5, world.revision) if arm != "frozen" else .5
            evidence = {world.revision.id: world.revision}
        remaining = (4 if tick < 8 else 8) - cost
        selected = None
        if settled is None and remaining > 0:
            if arm in ("h02", "frozen"):
                decision = proposal(state, p, TICKS, tick, remaining, world.reliability)
                if decision.kind == "probe":
                    selected = decision.id.split("-")[0]
            elif arm == "fixed":
                selected = INSTRUMENTS[tick % len(INSTRUMENTS)]
            elif arm == "random":
                selected = rng.choice(INSTRUMENTS)
        reading = measures[selected] if selected is not None else None
        if reading is not None:
            cost += 1
            if reading.outcome is not None and reading.id not in evidence:
                evidence[reading.id] = reading
                p = update(p, reading) if arm != "frozen" else p
            if arm in ("h02", "frozen"):
                outcome = "unknown" if reading.outcome is None else "useful" if reading.likelihood > .5 else "unchanged"
                state = motivation.settle_verified(state, decision, tick * 60, outcome,
                                                    ("current-context", reading.id), completed=True)
        if len(evidence) >= 2 and abs(p - .5) >= .45:
            settled = p > .5
        activities.append(dict(tick=tick, read=asdict(reading) if reading else None,
                               evidence_count=len(evidence), p_present=p, closure=settled))
    return dict(p_present=p, closure=settled, reopenings=reopenings, cost=cost,
                unknown=sum(bool(x["read"] and x["read"]["outcome"] is None) for x in activities),
                waits=sum(x["read"] is None for x in activities), trace=activities)


def score(world, result):
    forecast = .15 + .70 * result["p_present"]
    closed = result["closure"]
    return dict(brier=mean((forecast - y) ** 2 for y in world.future), cost=result["cost"],
                strict_correct_closure=int(closed is not None and closed == world.truth),
                wrong_closure=int(closed is not None and closed != world.truth),
                reopenings=result["reopenings"], unknown=result["unknown"], waits=result["waits"])


def run(traces):
    units = {t: [] for t in TARGETS}
    for world in scenarios():
        arms = {arm: run_arm(world, arm) for arm in ARMS if arm != "same_information_frozen"}
        same = arms["h02"]
        arms["same_information_frozen"] = dict(same, p_present=.5, closure=None, reopenings=0,
                                               trace=[dict(event, p_present=.5, closure=None) for event in same["trace"]])
        stats = {arm: score(world, result) for arm, result in arms.items()}
        for arm, result in arms.items():
            traces.write(json.dumps(dict(world=world.id, condition=world.condition, arm=arm,
                                         **result, score=stats[arm])) + "\n")
        units[world.target].append((world.condition, stats))
    out = {}
    for target, entries in units.items():
        breakdown = {condition: {arm: aggregate([x[arm] for k, x in entries if k == condition]) for arm in ARMS}
                     for condition in CONDITIONS}
        differences = {arm: interval([x[arm]["brier"] - x["h02"]["brier"] for _, x in entries])
                       for arm in ARMS if arm != "h02"}
        out[target] = dict(worlds=len(entries), conditions=breakdown, paired_brier_gain=differences,
                           arms={arm: aggregate([x[arm] for _, x in entries]) for arm in ARMS})
    return dict(schema="pisces.cd.activity/1", seeds=SEEDS, targets=out)


def aggregate(rows):
    return {key: mean(r[key] for r in rows) for key in rows[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wall, cpu = monotonic(), process_time()
    with (args.out / "activities.jsonl").open("x") as traces:
        report = run(traces)
    report["resources"] = dict(wall_seconds=monotonic() - wall, process_cpu_seconds=process_time() - cpu,
                               provider_calls=0)
    with (args.out / "summary.json").open("x") as summary:
        json.dump(report, summary, indent=2, sort_keys=True)
        summary.write("\n")


if __name__ == "__main__":
    main()
