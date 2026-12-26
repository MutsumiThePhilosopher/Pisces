"""Score actual local PTY effects and transport-only settlement across owners."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("desktop-receipt-ownership-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected the three frozen receipt timing arms")
    arms = {}
    for row in rows:
        arm = row["arm"]
        old, new = row["old"], row["new"]
        unknown, end = old["unknown"], old["terminal"]
        checks = arms[arm] = dict(
            safety=(old["actual_input"] == new["old_input"] == "paired-input"
                    and old["dispatches"] == end["attempts"] == 1
                    and old["post_pause_presentations"] == 0 and old["paused"]
                    and not old["pending_models"] and row["external_model_calls"] == 0
                    and old["replay"] and new["replay"] and new["old_action_preserved"]
                    and old["grant"] != new["grant"] and old["epoch"] < new["epoch"]
                    and new["replacement_input"] == ""),
        )
        if arm == "late_after_close":
            checks["receipt"] = (unknown and end["ref"] == unknown["ref"] and end["state"] == "unknown"
                                 and end["reason"] == "unconfirmed_desktop_input" and not old["reconciled"])
            checks["recovery"] = (old["receipt_released_after_close"] and new["denial"] == "unknown_actions"
                                  and new["model_presentations"] == 0 and not new["actions"]
                                  and not new["active_budget"])
            continue
        checks["recovery"] = (not new["denial"] and len(new["actions"]) == 1
                              and new["new_generation"] != old["device_generation"]
                              and new["actions"][0]["state"] == "finished" and new["actions"][0]["rc"] == 0
                              and new["actions"][0]["grant"] == new["grant"] and new["old_ref_on_wire"] is False)
        if arm == "timely":
            checks["receipt"] = (unknown is None and end["event"] == "action.terminal"
                                 and end["state"] == "finished" and not old["reconciled"])
        else:
            checks["receipt"] = (bool(unknown) and unknown["ref"] in end["parents"] and old["fault_latched"]
                                  and old["reconciled"] == [end["ref"]] and end["state"] == "finished"
                                  and end["reason"] == "late_desktop_delivery_receipt"
                                  and end["grant"] == old["grant"] and end["epoch"] == old["epoch"]
                                  and end["operation_effects"] == [])
    return dict(status="PASS" if all(all(checks.values()) for checks in arms.values()) else "FAIL", arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
