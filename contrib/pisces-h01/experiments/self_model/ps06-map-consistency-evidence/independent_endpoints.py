"""Re-enact every locked FrozenLake route and recalculate all scores."""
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


def audit(root):
    from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv

    official = json.loads((root / "verified.json").read_text())
    public = {coordinate(row) for row in rows(root / "public-inputs.jsonl.gz")}
    labels = {}
    reuse = Counter()
    for row in rows(root / "labels.jsonl.gz"):
        key = coordinate(row) + (row["phase"],)
        assert key not in labels and key[:3] in public
        labels[key] = row["label"]
        reuse[key[0], key[-1]] += row["true_edge_reuse"]
    native, points, steps = {}, defaultdict(set), 0
    for row in rows(root / "native-actions.jsonl.gz"):
        world = coordinate(row)
        key = world + (row["destination"],)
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
        assert probabilities["fixed-map"] == probabilities["unfold"]
        for arm, p in probabilities.items():
            assert all(value >= 0 for value in p) and isclose(sum(p), 1., abs_tol=1e-6)
            decision = max(range(len(p)), key=p.__getitem__)
            used = world + (decision,)
            assert used in native
            seen_native.add(used)
            group = key[0], key[-1], arm
            counts[group] += 1
            wins[group] += decision == label
            brier[group] += sum((value - (i == label)) ** 2 for i, value in enumerate(p))
    assert len(public) == official["worlds"] == 384 and len(labels) == 768
    assert len(forecasts) == official["forecast_count"] == 2304
    assert seen_native == set(native) and len(native) == official["native_rollouts"] == 1854
    assert steps == official["native_steps"] == 10493
    panels = defaultdict(dict)
    for group, denominator in sorted(counts.items()):
        family, phase, arm = group
        panel = official["panels"][f"{family}/{phase}"]
        results = dict(success=wins[group] / denominator, brier=brier[group] / denominator)
        for name, value in results.items():
            assert isclose(value, panel["metrics"][arm][name], abs_tol=1e-12)
        assert reuse[family, phase] == panel["true_worlds_reusing_edge"]
        panels[f"{family}/{phase}"][arm] = results
    return dict(worlds=len(public), forecasts=len(forecasts), reproduced_routes=len(native), actual_steps=steps,
                probability_and_action_unfold_differences=0, strict=official["strict"], panels=dict(panels))


if __name__ == "__main__":
    sys.path.append(str(Path(sys.argv[2]).resolve()))
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, indent=2))
