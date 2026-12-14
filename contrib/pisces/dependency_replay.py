"""Discover prerequisites from receipts and bounded counterfactual checks."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from statistics import mean

ITEMS = ("atlas", "birch", "cedar", "dune")
ALWAYS, NOISE = len(ITEMS), len(ITEMS) + 1
HYPOTHESES = tuple(range(len(ITEMS) + 2))
HYPOTHESIS_NAMES = (*ITEMS, "always_ready", "noise")
PRIOR = tuple(1 / len(HYPOTHESES) for _ in HYPOTHESES)
PAST_ALL_READY = (True,) * len(ITEMS)
PAST_NONE_READY = (False,) * len(ITEMS)
FAILURE_COST = 8
MISSED_COST = 3
CHECK_COST = .5
BUDGET = 2
TRIALS = 64
SEEDS = (821, 829, 839)


def acceptance(hypothesis, ready):
    if hypothesis == NOISE:
        return .5
    return float(hypothesis == ALWAYS or ready[hypothesis])


def test_frame(item):
    return tuple(index != item for index in range(len(ITEMS)))


def predict(belief, ready):
    return sum(weight * acceptance(h, ready) for h, weight in enumerate(belief))


def observing(belief, ready, success):
    revised = tuple(weight * (acceptance(h, ready) if success else 1 - acceptance(h, ready))
                    for h, weight in enumerate(belief))
    chance = sum(revised)
    return chance, tuple(weight / chance for weight in revised) if chance else None


def forecasts(belief, ready, choices, depth):
    possible = predict(belief, ready)
    costs = {"proceed": FAILURE_COST * (1 - possible), "defer": MISSED_COST * possible}
    if depth:
        for item in choices:
            remaining = tuple(other for other in choices if other != item)
            test_cost = CHECK_COST
            for observed in (False, True):
                chance, posterior = observing(belief, test_frame(item), observed)
                if chance:
                    test_cost += chance * min(forecasts(posterior, ready, remaining, depth - 1).values())
            costs[ITEMS[item]] = test_cost
    return costs


@dataclass(frozen=True)
class Workbench:
    prerequisite: int
    ready: tuple
    grants: tuple
    probe_draws: tuple
    outcome_draw: float
    revoke_on_check: bool = False

    def check(self, item, revoked):
        if revoked or item not in self.grants:
            return {"item": ITEMS[item], "status": "revoked", "cost": 0}
        alternate = test_frame(item)
        observed = self.probe_draws[item] < acceptance(self.prerequisite, alternate)
        return {"item": ITEMS[item], "status": "observed", "alternate": alternate, "accepted": observed, "cost": CHECK_COST}

    def actual_ready(self):
        return self.outcome_draw < acceptance(self.prerequisite, self.ready)


def learn_from_history(prerequisite, rng, *, had_verified_checks=False):
    belief = PRIOR
    history = []
    snapshots = [PAST_ALL_READY, PAST_NONE_READY] * 5
    if had_verified_checks:
        snapshots.extend(test_frame(item) for item in range(len(ITEMS)))
    for ready in snapshots:
        accepted = rng.random() < acceptance(prerequisite, ready)
        _, belief = observing(belief, ready, accepted)
        history.append({"ready": ready, "accepted": accepted})
    return belief, history


def replay(world, belief, strategy):
    original_ready = world.ready
    starting_belief = belief
    eligible = world.grants
    receipts = []
    charged = 0
    if strategy == "known":
        belief = tuple(float(h == world.prerequisite) for h in HYPOTHESES)
    depth = {"one_step": 1, "two_steps": 2, "audit_known": 2}.get(strategy, 0)
    while True:
        estimates = forecasts(belief, world.ready, eligible, min(depth, BUDGET - charged))
        chosen = min(estimates, key=estimates.get)
        if strategy == "fixed_checks" and eligible and charged < BUDGET:
            chosen = ITEMS[eligible[0]]
        if strategy == "audit_known" and not receipts and chosen == "proceed" and not all(world.ready):
            leading = max(HYPOTHESES, key=belief.__getitem__)
            if leading in eligible and belief[leading] >= .99:
                chosen = ITEMS[leading]
        if chosen in ("proceed", "defer"):
            break
        item = ITEMS.index(chosen)
        receipt = world.check(item, world.revoke_on_check)
        before = belief
        reopened = False
        if receipt["status"] == "observed":
            chance, revised = observing(belief, receipt["alternate"], receipt["accepted"])
            reopened = strategy == "audit_known" and chance < .01
            if reopened:
                _, revised = observing(PRIOR, receipt["alternate"], receipt["accepted"])
            belief = revised
            eligible = tuple(other for other in eligible if other != item)
            charged += 1
        else:
            assert receipt["cost"] == 0
            eligible = ()
        receipts.append({**receipt, "before": before, "after": belief, "forecasts": estimates, "reopened_hypotheses": reopened})
    assert charged <= BUDGET and world.ready == original_ready
    actual = world.actual_ready()
    terminal_cost = (0 if actual else FAILURE_COST) if chosen == "proceed" else (MISSED_COST if actual else 0)
    best = max(HYPOTHESES, key=belief.__getitem__)
    return {"receipts": receipts, "charged": charged, "predicted_ready": predict(belief, world.ready),
            "best_prerequisite": ITEMS[best] if best < len(ITEMS) and belief[best] >= .99 else None,
            "visible_ready": original_ready, "starting_belief": starting_belief,
            "scoring_prerequisite": HYPOTHESIS_NAMES[world.prerequisite],
            "action": chosen, "ready_at_scoring": actual, "terminal_cost": terminal_cost,
            "total_cost": terminal_cost + sum(receipt["cost"] for receipt in receipts)}


def cases(seed, name):
    rng = random.Random(seed)
    for _ in range(TRIALS):
        prerequisite = rng.randrange(len(ITEMS))
        old = prerequisite
        grants = tuple(range(len(ITEMS)))
        pending = rng.sample(range(len(ITEMS)), 2 if name == "two_pending" else 1)
        if name == "all_ready":
            pending = []
        if name == "no_grant":
            grants = ()
        if name == "noise":
            prerequisite = old = NOISE
        if name == "no_prerequisite":
            prerequisite = old = ALWAYS
        if name == "changed_prerequisite":
            prerequisite = (old + 1) % len(ITEMS)
            pending = [prerequisite]
        ready = tuple(item not in pending for item in range(len(ITEMS)))
        world = Workbench(prerequisite, ready, grants, tuple(rng.random() for _ in ITEMS), rng.random(), name == "revoked")
        belief, history = learn_from_history(old, rng, had_verified_checks=name in {"verified_stable", "changed_prerequisite"})
        yield world, belief, history


def summary(results, worlds):
    receipts = [receipt for item in results for receipt in item["receipts"]]
    return {"mean_cost": mean(item["total_cost"] for item in results),
            "charged_checks": sum(item["charged"] for item in results),
            "revoked_checks": sum(receipt["status"] == "revoked" for receipt in receipts),
            "false_proceeds": sum(item["action"] == "proceed" and not item["ready_at_scoring"] for item in results),
            "reopened_hypotheses": sum(receipt["reopened_hypotheses"] for receipt in receipts),
            "missed_ready": sum(item["action"] == "defer" and item["ready_at_scoring"] for item in results),
            "correct_prerequisites": sum(world.prerequisite < len(ITEMS) and item["best_prerequisite"] == ITEMS[world.prerequisite]
                                         for item, world in zip(results, worlds))}


def experiment():
    results = {}
    regimes = ("one_pending", "two_pending", "all_ready", "no_grant", "revoked", "noise", "changed_prerequisite",
               "verified_stable", "no_prerequisite")
    for index, name in enumerate(regimes):
        cohort = [row for seed in SEEDS for row in cases(seed + index * 100, name)]
        worlds = [world for world, _, _ in cohort]
        if name not in {"noise", "changed_prerequisite", "verified_stable"}:
            assert all(len(set(belief[:len(ITEMS)])) == 1 for _, belief, _ in cohort)
        strategies = {}
        for strategy in ("no_checks", "fixed_checks", "one_step", "two_steps", "audit_known", "known"):
            scored = [replay(world, belief, strategy) for world, belief, _ in cohort]
            strategies[strategy] = {"summary": summary(scored, worlds), "cases": scored}
        results[name] = {"opportunities": len(cohort), "first_history": cohort[0][2], "arms": strategies}
    return {"protocol": "prerequisite-discovery-under-confounding-v2", "hypotheses": HYPOTHESIS_NAMES,
            "maximum_paid_checks": BUDGET, "check_cost": CHECK_COST, "false_proceed_cost": FAILURE_COST,
            "missed_ready_cost": MISSED_COST, "regimes": results}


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
