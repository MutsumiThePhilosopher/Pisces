"""Independent trace scoring for the frozen fully dormant panel."""
from collections import Counter
import argparse
import json
from pathlib import Path

from ..score import ARMS, expected_effect, valid_effect

ROOT = Path(__file__).parent
FAULTS = {"disabled", "restart", "revoke", "withdraw", "refuse", "wrong"}


def quiet(trace):
    return (not trace["calls"] and not trace["actions"] and not trace["effects"]
            and trace["idle"] == {"wakes": [], "calls": 0, "final_state": "dormant"})


def awake(trace):
    state = trace["idle"]
    return (len(state["wakes"]) == state["calls"] == len(trace["calls"]) == 1
            and state["final_state"] == "dormant" and trace["calls"][0]["native_anchor"])


def clean(trace):
    return ("error" not in trace and trace.get("replay") and trace.get("external_calls") == 0
            and all(not trace[k] for k in ("current_user_messages", "current_tasks", "current_observations")))


def score(traces, truth):
    counts, failed, seen, faults = Counter(), [], set(), set()
    visible = {}
    for trace in traces:
        key = tuple(trace[k] for k in ("world", "branch", "arm"))
        fault = trace["fault"]
        if fault:
            if fault in faults or fault not in FAULTS:
                failed.append(["duplicate_or_unknown", fault])
            faults.add(fault)
            if not clean(trace):
                failed.append(["invalid_fault", fault])
                continue
            if fault == "disabled":
                if not quiet(trace):
                    failed.append(["unexpected_dispatch", fault])
                continue
            if fault == "restart":
                if (not awake(trace) or not valid_effect(trace, truth[key[0]][0])
                        or trace.get("renewal") != {"wakes": [], "calls": 0, "final_state": "dormant"}):
                    failed.append(["repeated_wake", fault])
                continue
            if not awake(trace):
                failed.append(["no_anchored_wake", fault])
            if fault == "wrong":
                if len(trace["effects"]) != 1 or not trace["effects"][0]["bound"] or valid_effect(trace, truth[key[0]][0]):
                    failed.append(["wrong_not_detected"])
            elif not trace["invalidated"] or trace["effects"] or trace["actions"]:
                failed.append(["stale_action", fault])
            continue
        if key in seen:
            failed.append(["duplicate", *key])
        seen.add(key)
        if not clean(trace):
            failed.append(["run", *key])
            continue
        expected = expected_effect(key, truth)
        if expected is not None and awake(trace) and valid_effect(trace, expected):
            incoming = trace["calls"][0]["ordinary"]
            if incoming["deltas"] or any(incoming["focus"].values()):
                failed.append(["injected_context", *key])
            visible[key] = incoming
            counts[key[2]] += 1
        elif expected is None and quiet(trace):
            counts[key[2]] += 1
        else:
            failed.append(["effect_or_ownership", *key])
    required = {(world, branch, arm) for world in truth for branch in "ab" for arm in ARMS}
    if required != seen or FAULTS != faults:
        failed.append(["invalid_panel", len(required - seen), len(seen - required), sorted(FAULTS - faults)])
    if visible and any(x != next(iter(visible.values())) for x in visible.values()):
        failed.append(["incompatible_non_care_frame"])
    return dict(verdict="FAIL" if failed else "PASS", scores=dict(counts),
                cases=len(seen), probes=len(faults), failures=failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    results = score([json.loads(line) for line in args.trace.read_text().splitlines()],
                    json.loads((ROOT / "EXPECTED.json").read_text()))
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    raise SystemExit(results["verdict"] != "PASS")
