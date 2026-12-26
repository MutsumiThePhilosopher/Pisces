"""Re-enact every locked FrozenLake route and recalculate all scores."""
import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys


def rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def coordinate(row):
    return row["family"], row["pair"], row["twin"]


def audit(root, reference_arm="fixed-map"):
    from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv

    official = json.loads((root / "verified.json").read_text())
    if reference_arm == "refine":
        choice_key, forecast_key, path_key = "choice", "forecasts", "executed_paths"
        expected = 288, 1728, 718, 3874
    else:
        choice_key, forecast_key, path_key = "destination", "forecast_count", "native_rollouts"
        expected = 384, 2304, 1854, 10493
    public = {coordinate(row) for row in rows(root / "public-inputs.jsonl.gz")}
    labels = {}
    reuse = Counter()
    for row in rows(root / "labels.jsonl.gz"):
        key = coordinate(row) + (row["phase"],)
        assert key not in labels and key[:3] in public
        labels[key] = row["label"]
        reuse[key[0], key[-1]] += row.get("true_edge_reuse", 0)
    native, points, steps = {}, defaultdict(set), 0
    for row in rows(root / "native-actions.jsonl.gz"):
        world = coordinate(row)
        key = world + (row[choice_key],)
        assert world in public and key not in native and row["final"] not in points[world]
        env = FrozenLakeEnv(desc=row["board"], is_slippery=False)
        start, _ = env.reset(seed=349)
        trace = [int(start)]
        assert len(row["actions"]) == row["steps"] > 0
        for index, action in enumerate(row["actions"], 1):
            observed, reward, terminated, truncated, _ = env.step(action)
            trace.append(int(observed))
            end = index == len(row["actions"])
            assert bool(terminated) == end and reward == int(end) and not truncated
        env.close()
        fingerprint = sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest()
        assert trace[-1] == row["final"] and fingerprint == row["fingerprint"]
        points[world].add(row["final"])
        native[key] = row["final"]
        steps += row["steps"]
    counts, brier, wins = Counter(), Counter(), Counter()
    forecasts, seen_native = set(), set()
    for row in rows(root / "forecasts.jsonl.gz"):
        world = coordinate(row)
        key = world + (row["phase"],)
        forecast = key + (row["seed"],)
        assert forecast not in forecasts
        forecasts.add(forecast)
        label = labels[key]
        probabilities = row["probabilities"]
        assert probabilities[reference_arm] == probabilities["unfold"]
        for evaluated_arm, p in probabilities.items():
            assert all(value >= 0 for value in p) and isclose(sum(p), 1., abs_tol=1e-6)
            decision = max(range(len(p)), key=p.__getitem__)
            used = world + (decision,)
            assert used in native
            seen_native.add(used)
            group = key[0], key[-1], evaluated_arm
            counts[group] += 1
            wins[group] += decision == label
            brier[group] += sum((value - (i == label)) ** 2 for i, value in enumerate(p))
    assert len(labels) == 2 * len(public) and seen_native == set(native)
    recorded = official["worlds"], official[forecast_key], official[path_key], official["native_steps"]
    assert (len(public), len(forecasts), len(native), steps) == recorded == expected
    panels = defaultdict(dict)
    for group, denominator in sorted(counts.items()):
        family, phase, evaluated_arm = group
        panel = official["panels"][f"{family}/{phase}"]
        results = dict(success=wins[group] / denominator, brier=brier[group] / denominator)
        for name, value in results.items():
            assert isclose(value, panel["metrics"][evaluated_arm][name], abs_tol=1e-12)
        if "true_worlds_reusing_edge" in panel:
            assert reuse[family, phase] == panel["true_worlds_reusing_edge"]
        panels[f"{family}/{phase}"][evaluated_arm] = results
    return dict(worlds=len(public), forecasts=len(forecasts), reproduced_routes=len(native), actual_steps=steps,
                probability_and_action_unfold_differences=0, strict=official["strict"], panels=dict(panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("gym_site", type=Path)
    parser.add_argument("--arm", choices=("fixed-map", "refine"), default="fixed-map")
    args = parser.parse_args()
    sys.path.append(str(args.gym_site.resolve()))
    print(json.dumps(audit(args.result, args.arm), sort_keys=True, indent=2))
