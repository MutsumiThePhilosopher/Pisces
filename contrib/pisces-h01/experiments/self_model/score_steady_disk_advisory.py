"""Independent scoring of same-need disk refresh at native first presentation."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("steady-disk-advisory-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one trace for each frozen disk refresh arm")
    outcomes = {}
    for row in rows:
        arm = row["arm"]
        steady = arm == "steady"
        low, new = row["low"], row["relief"]
        limit = 4 * row["floor"]
        origin = row["original"]
        wire, = row["carried"]
        checks = outcomes[arm] = dict(
            verified_samples=bool(
                row["floor"] < low["free"] <= limit and low["owner_matches"]
                and low["sensor"] == new["sensor"] == "statvfs"
                and new["owner_matches"] == (arm != "other_owner")
                and low["ref"] != new["ref"] and new["at"] > low["at"]
                and (new["free"] > limit) == (arm == "recovered")
                and (new["free"] <= row["floor"]) == (arm == "critical")
                and abs(low["independent"] - low["free"]) <= row["measurement_tolerance"]
                and abs(new["independent"] - new["free"]) <= row["measurement_tolerance"]
            ),
            initial_offer=row["reserved"][0] == {"request": origin["request"], "notice": low["ref"]},
            first_admission=(
                origin["presented"] and origin["accounting"] == "known" and origin["actions"] == 1
                and wire == {"request": origin["request"], "notice": low["ref"]}
                and len(row["reserved"]) == 1 if steady else
                not origin["presented"] and origin["accounting"] == "withdrawn" and origin["calls"] == 0
                and origin["actions"] == 0 and wire["request"] != origin["request"]
                and wire["notice"] != low["ref"] and len(row["reserved"]) == 2
            ),
            effects=bool(
                row["publications"] == 1 and row["observer"] == "observer" and row["observation_ref"]
                and row["observed"] == ("low" if wire["notice"] else "ordinary")
                and row["grant_unchanged"] and row["replay_matches"] and not row["pending"]
                and row["calls_after_stop"] == row["external_calls"] == 0
            ),
        )
    return dict(status="PASS" if all(all(x.values()) for x in outcomes.values()) else "FAIL",
                arms=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
