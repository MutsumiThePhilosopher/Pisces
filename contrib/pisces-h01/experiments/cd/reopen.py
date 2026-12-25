"""Independent diagnostic of the low-information, unclosed reversal case."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic, process_time

from pisces_h01.continuity.cognition_motivation import MotivationState

from .activity import Reading, proposal, update
from .experiment import interval
from .world import TARGETS


SEEDS = (79031, 92033, 99041)
RELIABILITY = {"a": .9, "b": .7}


def evaluate(claim, observed, verify):
    p = update(.5, claim)
    candidates = dict(RELIABILITY)
    samples = []
    for tick in range(2):
        decision = proposal(MotivationState(), p, 2, tick, 2 - tick, candidates)
        if decision.kind == "probe":
            instrument = decision.id.split("-")[0]
        elif verify:
            instrument = max(candidates, key=candidates.get)
        else:
            break
        del candidates[instrument]
        evidence = observed[instrument]
        samples.append(evidence)
        p = update(p, evidence)
    # Independent reports decide this registered closure check. Posterior
    # confidence is still reported, including when the check stays open.
    covered = [sample for sample in samples if sample.outcome is not None]
    closed = len(covered) == 2 and all(sample.outcome == claim.outcome for sample in covered)
    return dict(closure=claim.outcome if closed else None, p_present=p,
                evidence_ids=[sample.id for sample in covered], cost=len(samples),
                unknown=len(samples) - len(covered))


def run(traces):
    targets = {}
    for target in TARGETS:
        rows = []
        for seed in SEEDS:
            for index in range(8):
                world = f"{target}/{seed}/{index}"
                rng = Random(world)
                truth = rng.choice((True, False))
                claim_true = index < 6
                claim = Reading(f"{world}/revision", "reported_witness", truth if claim_true else not truth, .999)
                outcomes = {}
                for instrument, reliability in RELIABILITY.items():
                    covered = rng.random() >= .1
                    matches = rng.random() < reliability
                    value = (truth if matches else not truth) if covered else None
                    outcomes[instrument] = Reading(f"{world}/{instrument}", instrument, value, reliability)
                results = {arm: evaluate(claim, outcomes, verify=arm == "confirm_open")
                           for arm in ("h02", "confirm_open")}
                for result in results.values():
                    closed = result["closure"]
                    result["correct"] = int(closed is not None and closed == truth)
                    result["wrong"] = int(closed is not None and closed != truth)
                row = dict(world=world, observed_revision_correct=claim_true, arms=results)
                rows.append(row)
                traces.write(json.dumps(row) + "\n")
        effects = [r["arms"]["confirm_open"]["correct"] - r["arms"]["h02"]["correct"] for r in rows]
        arms = {arm: dict(correct=sum(r["arms"][arm]["correct"] for r in rows),
                          wrong=sum(r["arms"][arm]["wrong"] for r in rows),
                          mean_cost=mean(r["arms"][arm]["cost"] for r in rows),
                          unknown_reads=sum(r["arms"][arm]["unknown"] for r in rows))
                for arm in ("h02", "confirm_open")}
        targets[target] = dict(worlds=len(rows), misleading_claims=sum(not r["observed_revision_correct"] for r in rows),
                               arms=arms, paired_closure_gain=interval(effects),
                               no_wrong_closure=arms["confirm_open"]["wrong"] == 0)
    return dict(schema="pisces.cd.reopen/1", seeds=SEEDS, targets=targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wall, cpu = monotonic(), process_time()
    with (args.out / "closures.jsonl").open("x") as traces:
        report = run(traces)
    report["resources"] = dict(wall_seconds=monotonic() - wall, process_cpu_seconds=process_time() - cpu,
                               provider_calls=0)
    with (args.out / "summary.json").open("x") as summary:
        json.dump(report, summary, indent=2, sort_keys=True)
        summary.write("\n")


if __name__ == "__main__":
    main()
