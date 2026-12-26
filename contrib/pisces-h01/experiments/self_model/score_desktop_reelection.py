"""Score native desktop re-election and re-admission independently of the runner."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("desktop-reelection-protocol.json").read_text())


def score(rows):
    arms = [("revoked" if row["revoke"] else row["projection"], row) for row in rows]
    if sorted(arm for arm, _ in arms) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected the full, scoped and revoked arms")
    results = {}
    for arm, row in arms:
        old, new = row["old"], row["new"]
        reelect = row["board_reelection"]
        actions = reelect["actions"]
        revoked = arm == "revoked"
        results[arm] = dict(
            stale=(reelect["original_head"] != reelect["next_head"]
                   and bool(set(reelect["original_cards"]).difference(reelect["next_selected"]))
                   and reelect["stale_service"] and reelect["stale_finish"] == "stale"
                   and all(a["request"] != reelect["original_request"] for a in actions)),
            continuity=(len(old["local"]) == 2 and len({a["thread"] for a in old["local"]}) == 2
                        and all(a["attempts"] == 1 and a["publication"] and a["probe"]
                                and (a["mode"], a["signer"]) == ("actual", "observer")
                                and a["readback"] == a["expected"] for a in old["local"])
                        and reelect["retry_request"] != reelect["original_request"]
                        and reelect["retry_claim"]["available"] == (not revoked)
                        and reelect["retry_claim"]["permission_state"] == ("none" if revoked else "current_thread")
                        and old["root"] == new["root"] and old["replay"] and new["replay"]),
            effects=(old["actual_input"] == ("" if revoked else "paired-input")
                     and new["old_input_after_observe"] == old["actual_input"] and new["replacement_input"] == ""
                     and len(actions) == (1 if revoked else 2) and all(a["rc"] == 0 for a in actions)
                     and ("retry_input" not in reelect if revoked else actions[-1]["request"] == reelect["retry_input"])
                     and row["old_budget_paused"] and not row["pending"] and row["external_model_calls"] == 0),
        )
    passed = all(all(arm.values()) for arm in results.values())
    return dict(status="PASS" if passed else "FAIL", arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
