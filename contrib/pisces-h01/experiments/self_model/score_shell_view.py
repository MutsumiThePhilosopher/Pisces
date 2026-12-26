"""Apply the frozen requirements to unmodified signed readback traces."""
import json
from pathlib import Path
import sys


def score(trace, plan):
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if len(rows) != len(plan["arms"]) or {r["arm"] for r in rows} != plan["arms"].keys():
        raise ValueError("missing or duplicate frozen arm")
    arms = {}
    for row in rows:
        name = row["arm"]
        checks = {
            key: row[key] == value for key, value in plan["arms"][name].items() if key not in ("sent", "after")
        }
        checks.update(
            after=row["after"] in plan["arms"][name]["after"],
            sent=row["sent"]["value"] == plan["arms"][name]["sent"],
            wire=bool(row["sent"]["source"]) and row["sent"]["source"] == row["cursor"]
                and row["compiled"] == row["sent"]["value"] and row["sent"]["authority"] is None,
            action=row["readback"] == row["sent"]["value"] and bool(row["readback_ref"])
                and bool(row["readback_hash"]) and row["observer"] == "observer",
            billing=all(row[key] == value for key, value in plan["cost"].items())
                and row["presented"] and row["accounting"] == "known" and not row["pending"],
            control=row["attached"] and row["denied"] == "role_stopped_before_native_entry"
                and row["grant"] and row["replay"],
        )
        arms[name] = dict(checks, passed=all(checks.values()))
    passed = sum(value["passed"] for value in arms.values())
    return dict(arms=arms, passed=passed, threshold=plan["threshold"],
                verdict="PASS" if passed >= plan["threshold"] else "FAIL")


if __name__ == "__main__":
    plan = json.loads(Path(__file__).with_name("shell-view-protocol.json").read_text())
    result = score(Path(sys.argv[1]), plan)
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(result["verdict"] != "PASS")
