"""Score independent effects and signed per-task storage feedback."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("publication-feedback-scope-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one trace for each frozen feedback arm")
    arms = {}
    for row in rows:
        arm = row["arm"]
        first, second = row["first"]
        disabled = arm == "no_feedback"
        superseded = arm == "superseded"
        captured = [None, None] if disabled else [first["ref"], second["ref"]]
        continued = [None if superseded else captured[0], captured[1]]
        choice = "compact" if arm == "overlap" else "ordinary"
        flags = arms[arm] = dict(
            initial=bool(
                first["publication"] and second["publication"] and first["ref"] != second["ref"]
                and first["intent"] != second["intent"]
                and first["readback"] == ["observer", "actual", "first"]
                and second["readback"] == ["observer", "actual", "second"]
                and first["actual_bytes"] == second["actual_bytes"] == PLAN["payload_bytes"]
                and first["residual"] >= PLAN["interference_bytes"] // 2
                and abs(second["residual"]) < PLAN["interference_bytes"] // 2
            ),
            capture=row["captured"] == captured and all(
                term in row["signed_parents"] and intent in row["signed_parents"]
                for term, intent in [(record["ref"], record["intent"]) for record in row["first"]]
            ) if not disabled else row["captured"] == [None, None],
            feedback=row["at_followup"] == continued,
            effects=row["follow_readback"] == [
                ["observer", "actual", choice], ["observer", "actual", "ordinary"]
            ] and row["follow_allocation"] == [
                PLAN[f"{choice}_allocated"], PLAN["ordinary_allocated"]
            ] and row["follow_attempts"] == [1, 1] and row["follow_verified"] == [True, True],
            scope=bool(
                row["separate_scope"] and row["authority_absent"] and row["revoked"]
                and row["same_owner"] and row["replay"] and not row["pending"]
                and row["after_stop_requests"] == row["external_calls"] == 0
            ),
        )
        if superseded:
            flags["superseded"] = bool(row["stale_part_refused"] and row["fresh_first_omitted"]
                                       and row["replacement_plan"] == 2)
    return dict(status="PASS" if all(all(item.values()) for item in arms.values()) else "FAIL", arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
