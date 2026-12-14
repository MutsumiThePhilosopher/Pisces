"""Prequential fault recovery when a simulated observation channel drifts."""

import argparse
import json
from pathlib import Path
import random
from statistics import mean

from world_replay import HOLDOUT_SEED, Workbench, execute, fit_likelihood, posterior, rollouts

WINDOWS = (("stable", .9), ("drift", .5), ("restored", .9))
WINDOW_SIZE = 64
REFRESH_INTERVAL = 8
DECAY = .8


def likelihood(accuracy):
    return ((accuracy, 1 - accuracy), (1 - accuracy, accuracy))


def inspect(world, model):
    forecasts = rollouts(.5, model, 2)
    followup, signal, cost = world.step("probe")
    _, belief = posterior(.5, model, signal)
    result = execute(followup, belief, model, 1)
    first = {"prior_right": .5, "forecasts": forecasts, "action": "probe", "observed": signal, "cost": cost}
    return {"steps": [first, *result["steps"]], "cost": cost + result["cost"], "success": result["success"]}


def verified_signal(result):
    if result["steps"][0]["action"] != "probe":
        return None
    final = result["steps"][-1]
    chosen_right = final["action"] == "right"
    actual_right = chosen_right if final["observed"] else not chosen_right
    return int(result["steps"][0]["observed"] == actual_right)


def cohort(seed):
    rng = random.Random(seed)
    return [(phase, Workbench(int(rng.random() < .5), accuracy, (rng.random(),)))
            for phase, accuracy in WINDOWS for _ in range(WINDOW_SIZE)]


def replay(worlds, policy, initial):
    correct, support = initial * 8, 8.0
    rows = []
    for index, (phase, world) in enumerate(worlds):
        accuracy = correct / support
        model = likelihood(accuracy)
        costs = rollouts(.5, model, 2)
        schedule = policy == "refresh" and index % REFRESH_INTERVAL == 0
        forced = schedule and min(costs, key=costs.get) != "probe"
        result = inspect(world, model) if forced else execute(world, .5, model, 2)
        verified = verified_signal(result)
        if verified is not None and policy != "frozen":
            correct = DECAY * correct + verified
            support = DECAY * support + 1
        rows.append({"phase": phase, "event": index, "prior_accuracy": accuracy, "forced_probe": forced,
                     "verified_signal": verified, "next_accuracy": correct / support, "cost": result["cost"],
                     "success": result["success"], "steps": result["steps"]})
    phases = {}
    for phase, _ in WINDOWS:
        subset = [row for row in rows if row["phase"] == phase]
        observed = [row for row in subset if row["verified_signal"] is not None]
        phases[phase] = {"opportunities": len(subset), "successes": sum(row["success"] for row in subset),
                         "probes": len(observed), "forced_probes": sum(row["forced_probe"] for row in subset),
                         "mean_cost": mean(row["cost"] for row in subset),
                         "signal_brier": mean((row["prior_accuracy"] - row["verified_signal"]) ** 2 for row in observed)
                         if observed else None, "final_accuracy": subset[-1]["next_accuracy"]}
    return {"phases": phases, "rows": rows}


def experiment():
    original = fit_likelihood(.9, HOLDOUT_SEED - 1)
    accuracy = (original[0][0] + original[1][1]) / 2
    seeds = range(HOLDOUT_SEED + 100, HOLDOUT_SEED + 103)
    return {"protocol": "prequential-probe-drift-v1", "history_decay": DECAY,
            "refresh_interval": REFRESH_INTERVAL, "initial_accuracy": accuracy,
            "seeds": {str(seed): {policy: replay(cohort(seed), policy, accuracy)
                                  for policy in ("frozen", "adaptive", "refresh")} for seed in seeds}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(experiment(), indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
