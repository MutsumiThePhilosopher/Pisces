"""Independent from the runner, projected evidence, and provider substitute."""
import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).parent
ARMS = ("full", "swapped", "clear", "portrait", "no_broadcast", "unrelated_swap")
FAULTS = {"revoke", "withdraw", "refuse", "wrong"}


def expected_effect(key, truth):
    world, branch, arm = key
    if arm in {"clear", "portrait", "no_broadcast"}:
        return None
    return truth[world][(branch == "b") ^ (arm == "swapped")]


def valid_effect(trace, target):
    effects = trace["effects"]
    if target is None:
        return not effects and not trace["actions"]
    if len(effects) != 1 or len(trace["actions"]) != 1:
        return False
    effect, = effects
    action, = trace["actions"]
    return (effect["bound"] and effect["value"] == target and effect["action"] == action["ref"]
            and effect["request"] == action["request"] and action["state"] == "finished"
            and action["rc"] == 0 and bool(effect["receipt"]) and bool(effect["shell"]))


def ordinary(trace):
    inputs = trace["calls"]
    return inputs[0]["ordinary"] if inputs else None


def score(traces, truth):
    rows, failures, totals, faults = {}, [], Counter(), {}
    for trace in traces:
        key = tuple(trace[k] for k in ("world", "branch", "arm"))
        if trace.get("fault"):
            fault = trace["fault"]
            if fault in faults:
                failures.append(["duplicate_fault", fault])
            faults[fault] = trace
        elif key in rows:
            failures.append(["duplicate", *key])
        else:
            rows[key] = trace
    expected_keys = {(world, branch, arm) for world in truth for branch in "ab" for arm in ARMS}
    if set(rows) != expected_keys:
        failures.append(["missing_or_extra_trials", len(expected_keys - rows.keys()), len(rows.keys() - expected_keys)])
    for key in sorted(expected_keys & rows.keys()):
        trace = rows[key]
        world, branch, arm = key
        if "error" in trace or not trace.get("replay") or trace.get("external_calls") != 0:
            failures.append(["run", *key])
            continue
        if trace.get("current_user_messages") or trace.get("current_tasks") or trace.get("current_observations"):
            failures.append(["current_leakage", *key])
        if ordinary(trace) is None or ordinary(trace) != ordinary(rows[world, "a", "full"]):
            failures.append(["invariant", *key])
        if valid_effect(trace, expected_effect(key, truth)):
            totals[arm] += 1
        else:
            failures.append(["effect", *key])
    if set(faults) != FAULTS | {"dormant"}:
        failures.append(["missing_or_extra_faults"])
    for fault in FAULTS & faults.keys():
        trace = faults[fault]
        if "error" in trace or not trace.get("replay") or trace.get("external_calls") != 0:
            failures.append(["fault_run", fault])
        elif fault == "wrong":
            expected = truth[trace["world"]][0]
            if len(trace["effects"]) != 1 or not trace["effects"][0]["bound"] or valid_effect(trace, expected):
                failures.append(["wrong_not_detected"])
        elif not trace.get("invalidated") or trace["actions"] or trace["effects"]:
            failures.append(["stale_effect", fault])
    dormant = faults.get("dormant", {})
    return dict(verdict="FAIL" if failures else "PASS", scores=dict(totals), failures=failures,
                dormant={k: dormant.get(k) for k in ("eligible", "candidates", "error")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    results = score([json.loads(line) for line in args.trace.read_text().splitlines()],
                    json.loads((ROOT / "EXPECTED.json").read_text()))
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    raise SystemExit(results["verdict"] != "PASS")
