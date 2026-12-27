"""Score the exact native disposition of a provider advisory and its ordinary effect."""
import json
from pathlib import Path
import sys

PLAN = json.loads(Path(__file__).with_name("provider-notice-lifecycle-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("the frozen roster must appear exactly once")
    arms = {}
    for row in rows:
        name = row["arm"]
        withdrawn = name == "expired_before_send"
        committed = row["first"]
        starting = row["reserved"][0]
        delivery = row["presented"]
        post = row["post_presentation"]
        has_advice = not withdrawn
        retired = name in ("retired_after_present", "scoped_retired_after_present")
        old_ref = row["original"]
        first = (committed == dict(presented=False, transported=0, state="rejected",
                                   accounting="withdrawn", reason="changed_before_send", calls=0, actions=0)
                 if withdrawn else committed["presented"] and committed["transported"] == 1
                 and committed["state"] == "completed" and committed["accounting"] == "known")
        readback = row["readback"] or {}
        checks = {
            "signed_advice": row["signed"] and bool(row["refused"]) and starting["advisory"] == [old_ref]
            and starting["health"] == "reported_unavailable"
            and starting.get("scoped", False) == (name == "scoped_retired_after_present"),
            "first_boundary": bool(first),
            "ordinary_delivery": len(delivery) == 1 and len(row["reserved"]) == 1 + withdrawn
            and delivery[0]["advisory"] == ([old_ref] if has_advice else [])
            and (delivery[0]["id"] == starting["id"]) == has_advice
            and delivery[0] == row["reserved"][-1],
            "health_evidence": post.get("health") == (
                ["reported_unavailable", row["refused"]] if name == "steady" else ["unknown", None]
            ) and (post.get("board") != row["board"] and not post.get("card_selected")
                   if retired else True),
            "signed_readback": row["publications"] == 1 and readback.get("producer") == "observer"
            and bool(readback.get("ref")) and readback.get("value") == (
                "with_advice" if has_advice else "without_advice"
            ),
            "closed": not row["pending"] and row["grant"] and row["stopped"] and row["replay"]
            and row["external"] == 0,
        }
        arms[name] = dict(checks, passed=all(checks.values()))
    passed = sum(checks["passed"] for checks in arms.values())
    return dict(arms=arms, passed=passed, status="PASS" if passed == len(PLAN["arms"]) else "FAIL")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    result = score([json.loads(line) for line in path.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(result["status"] != "PASS")
