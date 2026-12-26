"""Independently compare the frozen desktop change interleavings."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("desktop-presentation-protocol.json").read_text())
INVALIDATED = {"revoked_before_send", "replacement_before_send"}
PUBLICATION = {"kind": "verified_broker_publication", "files": 1, "directories": 0}


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected each frozen desktop boundary exactly once")
    result = {}
    for row in rows:
        arm = row["arm"]
        invalidated = arm in INVALIDATED
        original, first = row["original"], row["first"]
        checked, carried = row["checked"], row["carried"]
        request = checked[0]["request"]
        stale_generation = original["generation"]

        if invalidated:
            observed = (carried[0]["desktop"] or {}) if carried else {}
            later_request = (len(checked) == 2 and len(carried) == 1
                             and checked[-1]["request"] == carried[0]["request"] != request
                             and not (observed.get("available") and observed.get("generation") == stale_generation))
            boundary = first == dict(state="rejected", presented=False, transported=0, pending=False, actions=0,
                                     accounting="withdrawn", reason="changed_before_send", remote_calls=0)
            fresh = row["fresh_claim"] or {}
            new_context = not (fresh.get("available") and fresh.get("generation") == stale_generation)
        else:
            later_request = (len(checked) == len(carried) == 1 and carried[0] == checked[0])
            boundary = (first["state"] == "completed" and first["presented"] and first["transported"] == 1
                        and not first["pending"] and first["actions"] == 1 and first["accounting"] == "known")
            new_context = True

        replacement = True
        if arm == "replacement_before_send":
            latest = row["latest_claim"] or {}
            replacement = (row["sampled_replacement"] and latest.get("available") is True
                           and latest.get("generation") == row["new_generation"] != stale_generation)

        result[arm] = dict(
            compiled=(original["available"] is True and original["permission_state"] == "current_thread"
                      and checked[0]["desktop"] == original),
            first_boundary=boundary, admissible_request=later_request, fresh_context=new_context,
            replacement_generation=replacement,
            retained_result=(row["actions"] == [dict(state="finished", attempts=1, publication=PUBLICATION)]
                             and row["readback"] == dict(producer="observer", mode="actual", value="recorded")),
            closed=(row["same_grant"] and row["no_post_stop"] and not row["pending"] and not row["reconciliation"]
                    and row["replay"] and row["external_model_calls"] == 0),
        )
    return dict(status="PASS" if all(all(arm.values()) for arm in result.values()) else "FAIL", arms=result,
                model="offline_substitute", desktop="native_pty")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
