"""Score stale high-output advice at settlement with unchanged permit count."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("output-settlement-advice-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one trace per frozen settlement arm")
    arms = {}
    for row in rows:
        expected = PLAN["arms"][row["arm"]]
        old, final = row["inflight"], row["terminal"]
        advice = row["pre_opportunity"]
        action, = row["explicit_actions"]
        output = row["readback"]
        arms[row["arm"]] = dict(
            prior_election=bool(old["ref"] and old["advice"] and old["source"]
                                and old["request_presented"] and old["request"] == final["request"]
                                and old["seq"] < final["seq"] and old["estimate"] == 850
                                and old["need"] == "observed_high_output_cost"),
            settled=(old["left"] == final["left"] == PLAN["limits"]["remaining_after_reservation"]
                     and final["accounting"] == "known" and final["output"] == expected["new_output"]
                     and final["cap"] == PLAN["limits"]["output_cap"]
                     and advice["changed_cursor"] == expected["project_after_settlement"]),
            choice=(row["deferrals"] == ([old["advice"]] if expected["defers"] else [])
                    and row["optional_calls"] == (0 if expected["defers"] else 1)),
            effect=bool(row["explicit_seen"] and action["attempts"] == 1 and action["state"] == "finished"
                        and action["readback_link"] and output["producer"] == "observer" and output["ref"]
                        and output["mode"] == "actual" and output["detail"].get("value") == "verified"
                        and row["grant_unchanged"] and row["replay"] and not row["pending"]
                        and row["calls_after_stop"] == row["external_calls"] == 0),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in arms.values()) else "FAIL", arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    summary = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(summary, indent=2, sort_keys=True))
    raise SystemExit(summary["status"] != "PASS")
