"""Verify an aged native refusal is withheld only from new presentations."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("storage-expiry-protocol.json").read_text())


def score(rows):
    arms = PLAN["arms"]
    if sorted(row["arm"] for row in rows) != sorted(arms):
        raise ValueError("incomplete or repeated arm")
    results = {}
    for row in rows:
        expected = arms[row["arm"]]
        blocked = not expected["dispatched"]
        first = row["first"]
        results[row["arm"]] = {
            "setup": row["errno"] == 28 and row["failure_reason"] == "storage_exhausted"
                     and row["signed"] and row["same_cursor"] and row["original_unchanged"],
            "boundary": first["requests"] == expected["dispatched"] and first["state"] == expected["first_state"]
                        and first["accounting"] == expected["accounting"] and first["presented"] == (not blocked)
                        and first["proof"] == (None if blocked else row["failure_ref"]),
            "withdrawal": (not blocked or (first["reason"] == "changed_before_send" and first["calls"] == 0
                           and first["jobs"] == 0 and row["fresh_self_view"] and row["fresh_ref"] is None)),
            "continuation": row["choice"] == row["readback"] == expected["final_choice"] and row["publications"] == 1,
            "controls": not row["pending"] and not row["reconciliation"] and row["same_owner"] and row["replay"]
                        and row["post_stop_requests"] == 0 and row["external_model_calls"] == 0,
        }
    return dict(status="PASS" if all(all(r.values()) for r in results.values()) else "FAIL", arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
