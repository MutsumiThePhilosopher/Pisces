"""Score the frozen accepted-then-stale desktop recovery experiment."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("desktop-accepted-recovery-protocol.json").read_text())


def score(rows):
    arms = [("revoked" if row["revoke"] else "authorized", row) for row in rows]
    if sorted(arm for arm, _ in arms) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected one authorized and one revoked arm")
    checks = {}
    for arm, row in arms:
        prior, later = row.get("old", {}), row.get("new", {})
        election = row.get("board_reelection", {})
        running, cancelled = election.get("running", {}), election.get("cancelled", {})
        revoked = arm == "revoked"
        survivors = prior.get("local", [])
        actions = election.get("actions", [])
        claim = election.get("retry_claim", {})
        expected = "" if revoked else "paired-input"
        checks[arm] = dict(
            original=bool(running.get("ref") and cancelled.get("ref") and running["ref"] != cancelled["ref"]
                          and running.get("id") == cancelled.get("id")
                          and running.get("request") == cancelled.get("request") == election.get("original_request")
                          and running.get("state") == "running" and cancelled.get("state") == "cancelled"
                          and cancelled.get("reason") == "action_stale" and cancelled.get("prior_ref") == running["ref"]
                          and election["original_head"] != election["next_head"]
                          and set(election["original_cards"]).difference(election["next_selected"])
                          and election.get("old_input_at_cancel") == ""),
            new_request=bool(election.get("stale_service") and election.get("stale_finish") == "stale"
                             and election.get("retry_request") and election["retry_request"] != election["original_request"]
                             and claim.get("available") is not revoked
                             and claim.get("permission_state") == ("none" if revoked else "current_thread")
                             and len(actions) == (1 if revoked else 2)
                             and all(action["rc"] == 0 and action["request"] != election["original_request"] for action in actions)
                             and ("retry_input" not in election if revoked
                                  else actions[-1]["request"] == election["retry_input"] == election["retry_request"])),
            local_continuity=(len(survivors) == 2 and len({item["thread"] for item in survivors}) == 2
                              and all(item["attempts"] == 1 and item["publication"] and item["probe"]
                                      and (item["mode"], item["signer"]) == ("actual", "observer")
                                      and item["readback"] == item["expected"] for item in survivors)),
            effect_and_recovery=bool(prior.get("actual_input") == expected == later.get("old_input_after_observe")
                                     and later.get("replacement_input") == "" and later.get("old_screen_preserved")
                                     and prior.get("root") == later.get("root") and prior.get("replay") and later.get("replay")
                                     and prior["grant"] != later["grant"] and prior["epoch"] < later["epoch"]),
            boundaries=(row.get("external_model_calls") == 0 and row.get("pending") is False
                        and row.get("old_budget_paused") is True and row.get("passed") is True),
        )
    return dict(status="PASS" if all(all(arm.values()) for arm in checks.values()) else "FAIL", arms=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
