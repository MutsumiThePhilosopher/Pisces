"""Score isolated native startup under the existing operator controls."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("native-start-control-protocol.json").read_text())
RUNNING = {"normal", "scoped_responder_stop"}
STARTED = RUNNING | {"stop_during_start", "startup_failure", "local_pause_during_start"}


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected each frozen native startup arm once")
    arms = {}
    for row in rows:
        arm = row["arm"]
        expected = {"pause_during_recovery": "pause", "stop_during_recovery": "stop",
                    "guard_revoked": "operator_stop", "stop_during_start": "stop"}.get(arm)
        active = arm in RUNNING
        started = arm in STARTED
        actions = row["actions"]
        checks = arms[arm] = dict(
            closure=(row["replay"] and row["external_calls"] == 0 and not row["pending"]
                     and not row["dispatcher_after"] and not row["worker_after"]
                     and row["sampled_global_control"] == expected),
            admission=(row["entered"] == active and row["starts"] == int(started)
                       and row["start_budget_paused"] == ([True] if started else [])
                       and row["budget_exists"] == started and row["budget_paused"] == (True if started else None)),
        )
        if active:
            checks["effects"] = (row["decline"] is None and row["budget_used"] == row["provider_calls"] == 1
                                 and len(actions) == 1 and actions[0]["state"] == "finished"
                                 and actions[0]["attempts"] == 1 and actions[0]["publication"]
                                 and row["readback"] == ["observer", "actual", "started"])
        else:
            checks["effects"] = (row["decline"] == ("startup_fixture" if arm == "startup_failure" else "not_permitted")
                                 and row["budget_used"] in (0, None) and row["provider_calls"] == 0
                                 and not actions and row["readback"] is None)
    return dict(status="PASS" if all(all(checks.values()) for checks in arms.values()) else "FAIL", arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
