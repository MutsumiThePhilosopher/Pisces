"""Verify that signed storage refusal evidence reaches one authorized follow-up."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("storage-feedback-protocol.json").read_text())


def score(rows):
    arms = PLAN["arms"]
    if sorted(row["arm"] for row in rows) != sorted(arms):
        raise ValueError("incomplete or repeated arm")
    result = {}
    for row in rows:
        expected = arms[row["arm"]]
        proof = row["proof"]
        shown = proof == {"reason": "storage_exhausted", "receipt": row["first"]["ref"]}
        after, first = row["after"], row["before"]
        no_partial = first["detail"] == after["detail"] and first["inode"] == after["inode"]
        wrote = row["second"]["publication"]
        result[row["arm"]] = {
            "source": row["kernel"]["errno"] == expected["errno"] and row["first"]["reason"] == expected["cause"]
                      and row["worker_text_marker"] == (row["arm"] == "worker_exit"),
            "presented": shown if expected["presented"] else proof is None,
            "scope": row["outside"] is None and row["responder"] is None and row["after_revoke_declined"]
                     and row["preflight_live"] and row["signed_source"] == expected["presented"],
            "protected_target": (no_partial if expected["cause"] is not None else not no_partial)
                                and row["leftovers"] == 0,
            "recovery": bool(wrote and wrote["files"]==1 and row["second"]["state"]=="finished"
                             and row["observed_choice"]==row["chosen"]==expected["choice"]
                             and row["second"]["thread"]==row["first"]["thread"]),
            "bounds": row["same_owner"] and row["replay"] and not row["pending"]
                      and row["new_model_calls"]==0 and row["post_stop_requests"]==0,
        }
    return {"status": "PASS" if all(all(r.values()) for r in result.values()) else "FAIL",
            "arms": result, "new_model_calls": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
