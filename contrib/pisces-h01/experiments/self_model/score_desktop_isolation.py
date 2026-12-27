"""Check that desktop staleness does not erase independently sourced H02 facts."""
import json
from pathlib import Path
import sys

from .score_desktop_presentation import score as boundary_score

PLAN = json.loads(Path(__file__).with_name("desktop-isolation-protocol.json").read_text())


def score(rows):
    boundary = boundary_score(rows)["arms"]
    arms = {}
    for row in rows:
        name = row["arm"]
        initial = row["initial_view"]
        delivered, = row["carried"]
        prior_checks = all(boundary[name].values())
        verified_source = (
            bool(row["initial_sample"])
            and bool(initial["source"])
            and initial["storage"]["confidence"] == "measured"
            and type(initial["storage"]["value"]) is int
            and initial["shell"]["available"] is True
            and initial["identity"]["membership"] == "persistent_state"
            and initial["authority"] is None
        )
        if name in PLAN["desktop_invalidated"]:
            preserved = all(view[key] == initial[key] for view in (row["fresh_state"], delivered)
                            for key in PLAN["retain_on_fresh_entry"])
            sample, = row["samples_at_delivery"]
            same_sample = sample["ref"] == row["initial_sample"] and sample["owner_matches"]
            expected_storage = (initial["storage"] if same_sample else
                                dict(initial["storage"], confidence="unknown", value=None))
            storage = (row["fresh_state"]["storage"] == initial["storage"]
                       and delivered["storage"] == expected_storage)
            desktop = row["fresh_state"]["desktop"] is None and delivered["desktop"] is None
        else:
            preserved = all(delivered[key] == initial[key] for key in PLAN["retain_on_fresh_entry"])
            storage = delivered["storage"] == initial["storage"]
            desktop = delivered["desktop"] == initial["desktop"]
        checks = dict(prior_checks=prior_checks, known_source=verified_source,
                      retained_self_context=preserved, storage_lifecycle=storage, desktop_scope=desktop)
        arms[name] = dict(checks, passed=all(checks.values()))
    passed = sum(a["passed"] for a in arms.values())
    return dict(arms=arms, passed=passed, threshold=PLAN["threshold"],
                status="PASS" if passed == PLAN["threshold"] else "FAIL")


if __name__ == "__main__":
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    result = score(rows)
    print(json.dumps(result, indent=2, sort_keys=True))
    sys.exit(result["status"] != "PASS")
