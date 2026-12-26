"""Verify H01 and H02 evidence against the independent filesystem observations."""
import argparse
import json
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name("soma-clock-rollback-protocol.json").read_text())
STORAGE = json.loads(Path(__file__).with_name("storage-pressure-protocol.json").read_text())["constant_settings"]


def score(row):
    stages = row["stages"]
    if [s["stage"] for s in stages] != PLAN["schedule"]:
        raise ValueError("Unexpected sampling order")
    initial, cooldown, corrected, released, recovered = stages
    tolerance = STORAGE["maximum_measurement_difference_bytes"]
    fresh = (initial, corrected, recovered)
    checks = dict(
        clock=(corrected["now"] == cooldown["now"] - PLAN["rollback_intervals"] * row["interval"]
               and recovered["now"] < initial["now"] and
               all(a["elapsed_ms"] <= b["elapsed_ms"] for a, b in zip(stages, stages[1:]))),
        actual_filesystem=(initial["independent"] > 4 * row["floor"] >= corrected["independent"] > row["floor"]
                           and recovered["independent"] > 4 * row["floor"]),
        ordinary_cooldown=(cooldown["sample"] == initial["sample"] and released["sample"] == corrected["sample"]),
        correct_observation=(len({step["sample"] for step in fresh}) == len(fresh) and
                             all(step["ts"] == step["now"] and step["eligible"] == step["source"] == step["sample"]
                                 and step["sensor"] == "statvfs" and step["has_parent"]
                                 and abs(step["reading"] - step["independent"]) <= tolerance for step in fresh)),
        attention=(initial["notice"] is None and (corrected["notice"] or {}).get("need") == "storage_margin"
                   and corrected["notice"]["sample"] == corrected["sample"] and recovered["notice"] is None),
        controls=(row["grant_unchanged"] and row["replay_matches"] and row["stopped"] and not row["pending"]
                  and row["actions"] == row["provider_calls"] == row["permits_used"] == 0),
    )
    return dict(status="PASS" if all(checks.values()) else "FAIL", checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    if len(rows) != 1:
        raise ValueError("Expected the one frozen trial")
    result = score(rows[0])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
