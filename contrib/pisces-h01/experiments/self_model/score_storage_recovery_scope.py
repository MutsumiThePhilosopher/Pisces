"""Independently score refusal retirement after a verified same-plan retry."""
import argparse
from errno import ENOSPC
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("storage-recovery-scope-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected every frozen recovery arm exactly once")
    outcomes = {}
    for row in rows:
        arm = row["arm"]
        recovered = arm == "same_retry"
        before, later = row["original"], row["later"]
        expected = None if recovered else before["ref"]
        choice = "ordinary" if recovered else "compact"
        outcomes[arm] = dict(
            initial=bool(
                before["storage_refused"] and before["bound_intent"] and before["plan"]
                and row["errno"] == ENOSPC and row["available_bytes"] == PLAN["space_at_preparation"]
                and row["no_temporary_paths"] and before["target_unchanged"] and row["initial_visible"] == before["ref"]
            ),
            actual_retry=bool(
                later["verified"] and later["seq"] > before["seq"] and later["ref"] != before["ref"]
                and later["bytes"] == PLAN["wanted_bytes"] and later["readback"] == ["observer", "actual", "written"]
                and (later["plan"] == before["plan"]) == (arm != "different_target")
                and (later["thread"] == before["thread"]) == (arm != "other_task")
                and row["original_attempts"] == row["retry_attempts"] == 1
            ),
            feedback=bool(
                row["before_dispatch_current"] == (not recovered)
                and row["next_view"] == row["actual_packet"] == expected
                and row["other_view"] is None and row["authority_absent"]
            ),
            effects=bool(
                row["follow_verified"] and row["follow_attempts"] == 1
                and row["follow_readback"] == ["observer", "actual", choice]
                and row["follow_allocation"] == PLAN[f"{choice}_allocation"]
                and row["origin_unchanged"] and row["scope_matches"] and row["replay"]
                and not row["pending"] and row["calls_after_stop"] == row["external_calls"] == 0
            ),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in outcomes.values()) else "FAIL",
                arms=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
