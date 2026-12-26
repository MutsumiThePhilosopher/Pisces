"""Score device recovery from two isolated native PTY continuations."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("desktop-owner-recovery-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected exactly both recovery arms")
    results = {}
    for row in rows:
        old, new = row["old"], row["new"]
        initial, restored = old["claim"], new["claim"]
        revoked = row["arm"] == "revoked"
        results[row["arm"]] = dict(
            initial=(initial["generation"] == old["observed_generation"]
                     and initial["available"] and initial["permission_state"] == "current_thread"
                     and initial["membership"] == "device" and initial["ownership"] == "unknown"
                     and old["scope"] == "historical_estimate_not_permission" and old["authority"] is None),
            competition=(len(set(old["competing_inputs"])) == 2 and len(old["local"]) == 2
                         and len({effect["thread"] for effect in old["local"]}) == 2
                         and all(effect["claim"] and not effect["claim"]["available"]
                                 and effect["claim"]["permission_state"] == ("none" if revoked else "other_thread")
                                 and effect["publication"] and effect["attempts"] == 1
                                 and (effect["signer"], effect["mode"]) == ("observer", "actual")
                                 and effect["readback"] == effect["expected"] and effect["probe"]
                                 for effect in old["local"])),
            ownership=(old["root"] == new["root"] and old["grant"] != new["grant"]
                       and old["epoch"] < new["epoch"] and old["replay"] and new["replay"]
                       and new["old_actions_preserved"] and new["receipt"] not in old["terminals"]
                       and new["receipt_grant"] == new["grant"] and new["receipt_epoch"] == new["epoch"]),
            effects=(old["actual_input"] == ("" if revoked else "paired-input")
                     and new["old_input_after_observe"] == old["actual_input"]
                     and new["replacement_input"] == "" and new["old_screen_preserved"]
                     and restored["generation"] == new["observed_generation"] != old["observed_generation"]
                     and restored["available"] and restored["permission_state"] == "current_thread"
                     and restored["membership"] == "device" and new["authority"] is None and bool(new["screen_ref"])),
            costs=(row["external_model_calls"] == 0 and row["old_budget_paused"] and not row["pending"]),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in results.values()) else "FAIL", arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
