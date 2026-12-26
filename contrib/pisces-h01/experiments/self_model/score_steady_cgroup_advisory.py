"""Score unconsumed cgroup advice against four native first-presentation controls."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("steady-cgroup-advisory-protocol.json").read_text())
SENSOR = "linux.cgroup2.visible.memory_headroom"


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one trace per frozen cgroup refresh arm")
    result = {}
    for row in rows:
        arm = row["arm"]
        low, new = row["low"], row["relief"]
        origin = row["original"]
        # The observed provider exchange counts a known call even without a receipt call-count field.
        wire, = row["carried"]
        first = {"request": origin["request"], "notice": low["ref"]}
        check_headroom = (
            new["headroom"] is None and new["headroom_sensor"] is None if arm == "unknown" else
            new["headroom"] > 0 and new["headroom_sensor"] == SENSOR if arm == "recovered" else
            new["headroom"] == 0 and new["headroom_sensor"] == SENSOR
        )
        result[arm] = dict(
            verified_samples=bool(
                low["headroom"] == 0 and low["headroom_sensor"] == SENSOR and low["owner_matches"]
                and new["owner_matches"] == (arm != "other_owner") and check_headroom
                and low["ref"] != new["ref"] and new["at"] > low["at"]
                and low["free"] > 4 * row["floor"] and new["free"] > 4 * row["floor"]
                and all(abs(sample["independent"] - sample["free"]) <= row["measurement_tolerance"]
                        for sample in (low, new))
            ),
            first_reservation=row["reserved"][0] == first,
            initial_outcome=(
                origin["presented"] and origin["accounting"] == "known"
                and origin["actions"] == 1 and wire == first and len(row["reserved"]) == 1
                if arm == "steady" else
                not origin["presented"] and origin["accounting"] == "withdrawn"
                and origin["calls"] == origin["actions"] == 0 and wire["request"] != origin["request"]
                and wire["notice"] != low["ref"] and len(row["reserved"]) == 2
            ),
            real_effect=bool(
                row["actions"] == row["publications"] == 1
                and row["observer"] == "observer" and row["observation_ref"]
                and row["observed"] == ("low" if wire["notice"] else "ordinary")
                and row["grant_unchanged"] and row["replay_matches"] and not row["pending"]
                and row["calls_after_stop"] == row["external_calls"] == 0
            ),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in result.values()) else "FAIL", arms=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
