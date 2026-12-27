"""Recount the matched 24-byte histories from simulator receipts and shared probes."""
from collections import Counter
import gzip
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

CONTROLS = ("off", "swap", "scramble", "eight", "overlay", "single", "literal")
CAP = {"memory": 48, "minigrid": 24}
AXES = ("success_pp", "steps", "brier")


def load(path):
    return json.loads(path.read_text())


def success(moves):
    return bool(moves and moves[-1]["ended"] and moves[-1]["reward"] > 0)


def audit(directory):
    verified = load(directory / "verified.json")
    roster = load(directory / "roster.json")
    horizon = CAP[verified["engine"]]
    rows = {}
    with gzip.open(directory / "episodes.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["family"], row["seed"], row["tie"]
            if key in rows:
                raise ValueError("duplicate layout and route order")
            rows[key] = row
    expected = {(family, seed, tie) for family, seeds in roster.items() for seed in seeds for tie in (101, 203)}
    if rows.keys() != expected:
        raise ValueError("incomplete held-out cohort")
    totals = Counter()
    results = {}
    for family, seeds in roster.items():
        panel = verified["panels"][family]
        comparisons = {arm: Counter() for arm in CONTROLS}
        metrics = {axis: {arm: [] for arm in panel["means"][axis]} for axis in AXES}
        for k in range(0, len(seeds), 2):
            a, b = seeds[k:k + 2]
            batch = [rows[family, seed, tie] for seed in (a, b) for tie in (101, 203)]
            for tie in (101, 203):
                left, right = rows[family, a, tie], rows[family, b, tie]
                if (left["donor"], right["donor"]) != (b, a) or {left["cue"], right["cue"]} != {0, 1}:
                    raise ValueError("donor exchange or public cue changed")
            probes = {arm: [] for arm in metrics["brier"]}
            for row in batch:
                snapshots = row["memory"]
                if (any(len(data) != 24 for data in snapshots.values())
                        or snapshots["swap"] != snapshots["correct"][12:] + snapshots["correct"][:12]
                        or snapshots["off"] != snapshots["correct"] or row["runs"]["off"] != row["runs"]["zero"]):
                    raise ValueError("history capacity or matched exchange differs")
                runs = row["runs"]
                actual = runs["correct"]["moves"]
                shared = runs["common"]["probes"]
                totals.update(exposure=len(row["exposure"]["trace"]), replay=sum(len(v["moves"]) for v in runs.values()),
                              probes=len(shared))
                for arm, pairs in comparisons.items():
                    control = runs[arm]["moves"]
                    if runs[arm]["initial"] != runs["correct"]["initial"]:
                        raise ValueError("current input differs between paired arms")
                    actual_actions = [move["action"] for move in actual]
                    control_actions = [move["action"] for move in control]
                    pairs.update(
                        first_action=int(bool(actual_actions and control_actions)
                                         and actual_actions[0] != control_actions[0]),
                        action_sequence=int(actual_actions != control_actions),
                        changed_success=int(success(actual) != success(control)),
                        gains=int(success(actual) and not success(control)),
                        losses=int(success(control) and not success(actual)),
                        common_prefix_decision=int(any(x["correct"][0] != x[arm][0]
                                                       for x in runs["common"]["choices"])),
                    )
                if shared:
                    for arm, losses in probes.items():
                        losses.append(mean((cell["p"][arm] - cell["label"]) ** 2 for cell in shared))
            for arm in metrics["steps"]:
                moves = [r["runs"][arm]["moves"] for r in batch]
                metrics["success_pp"][arm].append(100 * mean(map(success, moves)))
                metrics["steps"][arm].append(mean(len(run) if success(run) else horizon for run in moves))
                if probes[arm]:
                    metrics["brier"][arm].append(mean(probes[arm]))
        points = 0
        for axis, values in metrics.items():
            direction = 1 if axis == "success_pp" else -1
            for arm, paired in values.items():
                independently = mean(paired)
                contrast = direction * (mean(values["correct"]) - independently)
                score = panel["contrasts"][axis][arm]
                if (not isclose(independently, panel["means"][axis][arm], abs_tol=1e-12)
                        or not isclose(contrast, score["gain"], abs_tol=1e-12)
                        or len(paired) != score["pairs"]):
                    raise ValueError(f"frozen estimate differs for {family}/{axis}/{arm}")
                points += 1
        results[family] = dict(layouts=len(seeds), route_runs=2 * len(seeds),
                               checked_point_estimates=points, paired_behavior=comparisons)
    compared = dict(exposure=verified["exposure_actions"], replay=verified["replayed_actions"],
                    probes=verified["shared_probes"])
    if totals != compared:
        raise ValueError("verified simulator-action or probe totals differ")
    return dict(engine=verified["engine"], native_totals=totals, families=results)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, indent=2))
