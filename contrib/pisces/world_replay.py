"""Action-conditioned planning on forkable, partially observed workbenches."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import random
from statistics import mean

PROBE_COST = 2
PREPARE_COST = 1
WRONG_COST = 10
CONTROL_SEED = 24019
HOLDOUT_SEED = 52943
TRIALS = 64
REGIMES = {
    "informative": (.5, .9, .9),
    "already-confident": (.9, .9, .9),
    "noise": (.5, .5, .5),
    "source-down": (.5, None, None),
    "rule-shift": (.5, .9, .5),
    "needs-preparation": (.5, .95, .95),
}


@dataclass(frozen=True)
class Workbench:
    goal: int
    signal_accuracy: float | None
    draws: tuple
    consumed: int = 0
    finished: bool = False
    locked: bool = False

    @property
    def source_online(self):
        return self.signal_accuracy is not None

    def step(self, action):
        if self.finished:
            raise ValueError("the operation already closed")
        if action == "probe":
            if self.signal_accuracy is None or self.locked or self.consumed >= len(self.draws):
                raise ValueError("probe unavailable")
            sample = self.draws[self.consumed]
            signal = self.goal if sample < self.signal_accuracy else 1 - self.goal
            return replace(self, consumed=self.consumed + 1), signal, PROBE_COST
        if action == "prepare":
            if not self.locked:
                raise ValueError("preparation unavailable")
            return replace(self, locked=False), "unlocked", PREPARE_COST
        if action not in {"left", "right"}:
            raise ValueError("unknown operation")
        correct = int(action == "right") == self.goal
        return replace(self, finished=True), correct, 0 if correct else WRONG_COST


def fit_likelihood(accuracy, seed):
    if accuracy is None:
        return None
    rng = random.Random(seed)
    counts = [[1, 1], [1, 1]]
    for goal in (0, 1):
        for _ in range(TRIALS):
            trial = Workbench(goal, accuracy, (rng.random(),))
            observed, signal, _ = trial.step("probe")
            _, completed, _ = observed.step("right" if goal else "left")
            assert completed
            counts[goal][signal] += 1
    return tuple(tuple(count / sum(row) for count in row) for row in counts)


def posterior(probability, likelihood, signal):
    right = probability * likelihood[1][signal]
    left = (1 - probability) * likelihood[0][signal]
    return right + left, right / (right + left)


def rollouts(probability, likelihood, depth, *, locked=False):
    costs = {"left": probability * WRONG_COST, "right": (1 - probability) * WRONG_COST}
    if likelihood is not None and depth > 1:
        if locked:
            costs["prepare"] = PREPARE_COST + min(rollouts(probability, likelihood, depth - 1).values())
            return costs
        probe = PROBE_COST
        for signal in (0, 1):
            chance, next_probability = posterior(probability, likelihood, signal)
            probe += chance * min(rollouts(next_probability, likelihood, depth - 1).values())
        costs["probe"] = probe
    return costs


def execute(workbench, probability, likelihood, depth):
    steps = []
    for remaining in range(depth, 0, -1):
        forecasts = rollouts(probability, likelihood if workbench.source_online else None, remaining, locked=workbench.locked)
        action = min(forecasts, key=forecasts.get)
        workbench, observed, cost = workbench.step(action)
        steps.append({"prior_right": probability, "forecasts": forecasts, "action": action, "observed": observed, "cost": cost})
        if workbench.finished:
            return {"steps": steps, "cost": sum(step["cost"] for step in steps), "success": observed}
        if action == "probe":
            _, probability = posterior(probability, likelihood, observed)
    raise AssertionError("plan failed to finish within its budget")


def test_branches():
    start = Workbench(1, .9, (.1, .3))
    left, left_result, _ = start.step("left")
    right, right_result, _ = start.step("right")
    after_probe, signal, _ = start.step("probe")
    assert not start.finished and start.consumed == 0
    assert left.finished and not left_result and right.finished and right_result
    assert after_probe.consumed == 1 and not after_probe.finished and signal == 1
    return {"left": left_result, "right": right_result, "probe": signal, "initial_state_unchanged": True}


def experiment():
    report = {}
    for index, (regime, (prior, learned_accuracy, real_accuracy)) in enumerate(REGIMES.items()):
        likelihood = fit_likelihood(learned_accuracy, CONTROL_SEED + index)
        oracle = None if real_accuracy is None else ((real_accuracy, 1-real_accuracy), (1-real_accuracy, real_accuracy))
        rng = random.Random(HOLDOUT_SEED + index)
        trials = [Workbench(int(rng.random() < prior), real_accuracy, (rng.random(), rng.random()),
                            locked=regime == "needs-preparation") for _ in range(TRIALS)]
        arms = {}
        for name, distribution, depth in (("direct", None, 1), ("learned-depth-2", likelihood, 2),
                                          ("learned-depth-3", likelihood, 3), ("known-likelihood-depth-3", oracle, 3)):
            cases = [execute(trial, prior, distribution, depth) for trial in trials]
            arms[name] = {"trials": len(cases), "successes": sum(case["success"] for case in cases),
                          "probe_count": sum(step["action"] == "probe" for case in cases for step in case["steps"]),
                          "prepare_count": sum(step["action"] == "prepare" for case in cases for step in case["steps"]),
                          "cost_mean": mean(case["cost"] for case in cases), "cases": cases}
        report[regime] = {"visible_prior": prior, "estimated_likelihood": likelihood, "arms": arms}
    return {"protocol": "forkable-probe-v1", "calibration_seed": CONTROL_SEED, "holdout_seed": HOLDOUT_SEED,
            "fork_check": test_branches(), "regimes": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(experiment(), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
