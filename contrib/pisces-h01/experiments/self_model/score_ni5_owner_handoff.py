"""Compare a late NI-5 computation with owner-scoped signed publication."""
import json
from pathlib import Path
import sys

PLAN = json.loads(Path(__file__).with_name("ni5-owner-handoff-protocol.json").read_text())
SCORE_KEYS = ("owner", "refs", "trial", "probability", "authority")


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one result for each frozen arm")
    results = {}
    for row in rows:
        arm, old, new, successor = (row[key] for key in ("arm", "old", "new", "successor"))
        which = PLAN["arms"][arm]
        expected = row[which] if which else None
        publications = row["advisories"]
        restarted = which != "old"
        signed = (expected and len(publications) == 1 and bool(publications[0]["ref"])
                  and all(publications[0][key] == expected[key] for key in SCORE_KEYS))
        checks = dict(
            initial=old["probability"] == PLAN["probability"] and old["authority"] is None
            and len(set(old["refs"])) == 2 and bool(old["trial"]) and old["collected_at"] < old["expires_at"],
            owner=(not restarted and successor is None) or (restarted and bool(successor)
            and successor[0] == old["owner"][0] + 1 and successor[1] != old["owner"][1]),
            fresh=(which != "new" and new is None) or (which == "new" and bool(new)
            and new["owner"] == successor and new["trial"] != old["trial"]
            and len(set(new["refs"])) == 2 and not set(new["refs"]) & set(old["refs"])
            and new["probability"] == PLAN["probability"] and new["authority"] is None
            and new["collected_at"] < new["expires_at"]),
            publication=signed if expected else publications == [],
            read_only=row["actions"] == row["predictions"] == row["compute"] == 0 and row["replay"],
        )
        results[arm] = dict(checks, passed=all(checks.values()))
    passed = sum(row["passed"] for row in results.values())
    return dict(arms=results, passed=passed, status="PASS" if passed == PLAN["threshold"] else "FAIL")


if __name__ == "__main__":
    receipt = Path(sys.argv[1])
    result = score([json.loads(line) for line in receipt.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(result["status"] != "PASS")
