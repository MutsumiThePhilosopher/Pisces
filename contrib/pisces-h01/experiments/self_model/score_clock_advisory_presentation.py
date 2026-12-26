"""Check an injected wall correction against the existing presentation arms."""
import argparse
import json
from pathlib import Path

from .score_storage_advisory_presentation import score as score_presentation
from .score_soma_clock_rollback import STORAGE


PLAN = json.loads(Path(__file__).with_name("clock-advisory-presentation-protocol.json").read_text())


def score(rows):
    result = score_presentation(rows)
    for row in rows:
        low, correction, relief = row["low"], row["correction"], row["relief"]
        fresh = row["arm"] == "fresh"
        checks = result["arms"][row["arm"]]
        checks["wire_calls"] = row["wire_calls"] == 1
        if fresh:
            checks["clock"] = correction is None and relief is None
            checks["recovery"] = low["eligible"] == low["ref"]
            continue

        checks["clock"] = (
            correction["before"] - correction["after"] == PLAN["rollback_intervals"] * row["interval"]
            and correction["after"] < low["ts"]
            and correction["latest"] == low["ref"] and correction["eligible"] is None
            and 0 <= low["elapsed_ms"] <= correction["elapsed_ms"] <= relief["elapsed_ms"]
        )
        checks["recovery"] = (
            relief["ref"] == relief["eligible"] and relief["ref"] != low["ref"]
            and correction["after"] <= relief["ts"] < low["ts"]
            and correction["independent"] > 4 * row["floor"] >= low["free"] > row["floor"]
            and relief["free"] > 4 * row["floor"]
            and abs(relief["free"] - relief["independent"]) <= STORAGE["maximum_measurement_difference_bytes"]
        )

    result["status"] = "PASS" if all(all(checks.values()) for checks in result["arms"].values()) else "FAIL"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
