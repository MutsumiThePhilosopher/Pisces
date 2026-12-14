"""Compare diagnosis with live reference checks on possibly drifting instruments."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from initiative import FAILURE_LIKELIHOOD, HYPOTHESES, PROBES, PROBE_COST, REFERENCE_RESULTS
from initiative_replay import Workbench, corpus, score, worker

SEEDS = (2039, 2053, 2063)
TRIALS = 12
SCENARIOS = {"local": "local", "shared": "shared", "recovered": "recovered", "one_shift": "instrument_shift", "peer_shift": "shared",
             "two_shifts": "concordant_shift", "stale_reference": "concordant_shift",
             "reference_unavailable": "instrument_shift", "revoked": "revoked", "budget_three": "instrument_shift"}


class ReferenceWorkbench(Workbench):
    def __init__(self, packet, hidden, reference_draws, scenario):
        super().__init__(packet, hidden)
        self.reference_draws = reference_draws
        self.scenario = scenario

    def frequency(self, probe, cause):
        if self.scenario == "peer_shift" and probe == "peer" and cause == "shared":
            return .1
        return super().frequency(probe, cause)

    def receive(self, issue):
        probe = issue["probe"]
        if not probe.startswith("reference-"):
            return super().receive(issue)
        self.register(issue)
        if self.hidden["regime"] == "revoked":
            return issue | {"status": "revoked"}
        instrument = probe.removeprefix("reference-")
        if instrument not in REFERENCE_RESULTS:
            raise ValueError("unknown reference instrument")
        if self.scenario == "stale_reference":
            frequency = FAILURE_LIKELIHOOD[instrument][HYPOTHESES.index("shared")]
        else:
            frequency = self.frequency(instrument, "shared")
        self.reads += 1
        return issue | {"status": "observed", "failed": self.reference_draws[instrument] < frequency}


def test_case(seed, trial, name):
    packet, hidden = corpus(seed, trial, SCENARIOS[name])
    controls = tuple(f"reference-{probe}" for probe in REFERENCE_RESULTS
                     if name != "reference_unavailable" or probe != "bypass")
    packet = packet | {"budget": 3 if name == "budget_three" else 4, "permissions": PROBES + controls}
    rng = random.Random(seed * 14003 + trial)
    draws = {probe: rng.random() for probe in REFERENCE_RESULTS}
    frame = hashlib.sha256(json.dumps(packet["frame"], sort_keys=True).encode()).hexdigest()
    return packet, hidden, draws, frame


def evaluate(packet, hidden, draws, frame, strategy, name):
    workbench = ReferenceWorkbench(packet, hidden, draws, name)
    result = worker(packet, workbench, strategy)
    trace = result["trace"]
    controls = [step for step in trace if "reference_passed" in step]
    target = [step for step in trace if "reference_passed" not in step]
    assert all(step["before"] == step["after"] for step in controls)
    if result["status"] == "concluded":
        assert sum(step["charged"] for step in target) >= 2
    if strategy in {"reference_filtered", "reference_adaptive"}:
        tested = {"repeat"}
        for step in trace:
            probe = step["request"]["probe"]
            if "reference_passed" in step:
                if step["reference_passed"] is True:
                    tested.add(probe.removeprefix("reference-"))
            else:
                assert probe in tested
    if name == "revoked":
        assert workbench.reads == 0 and all(step["before"] == step["after"] for step in trace)
    return {"frame_sha256": frame, "hidden_focus": hidden["focus"], "hidden_cause": hidden["cause"],
            "verified_probes": workbench.reads, "reference_probes": sum(step["charged"] for step in controls),
            "target_probes": sum(step["charged"] for step in target),
            "failed_reference": sum(step["reference_passed"] is False for step in controls), "result": result}


def experiment(probe_cost):
    results = {}
    for name in SCENARIOS:
        arms = {"corroborated": [], "reference_filtered": [], "reference_adaptive": []}
        for seed in SEEDS:
            for trial in range(TRIALS):
                packet, hidden, draws, frame = test_case(seed, trial, name)
                data = (packet | {"probe_cost": probe_cost}, hidden, draws, frame)
                for arm in arms:
                    arms[arm].append(evaluate(*data, arm, name) | {"seed": seed, "trial": trial})
        details = {}
        for arm, cases in arms.items():
            counts = score(cases)
            counts.update({key: sum(row[key] for row in cases)
                           for key in ("reference_probes", "target_probes", "failed_reference")})
            details[arm] = {"summary": counts, "cases": cases}
        results[name] = details
    return {"protocol": "reference-qualified-investigation-v1", "seeds": SEEDS, "trials_per_regime": TRIALS * len(SEEDS),
            "probe_cost": probe_cost, "regimes": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--probe-cost", type=float, choices=(PROBE_COST, PROBE_COST / 2), default=PROBE_COST)
    args = parser.parse_args()
    result = experiment(args.probe_cost)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
