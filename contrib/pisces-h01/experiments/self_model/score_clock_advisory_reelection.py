"""Score H03 re-election sharing the same ongoing native request."""
import argparse
import json
from pathlib import Path

from .score_soma_clock_rollback import STORAGE


PLAN = json.loads(Path(__file__).with_name("clock-advisory-reelection-protocol.json").read_text())


def score(rows):
    if sorted(row["variant"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one trace per frozen arm")
    results = {}
    for row in rows:
        name = row["variant"]
        stopped = name == "scoped_stop"
        board = row["reelection"]
        original = row["original"]
        low, relief = row["low"], row["relief"]
        results[name] = dict(
            election=(board["previous"] != board["current"]
                      and board["selected_before"] == [board["advisory"]]
                      and not board["selected_after"] and not board["advisory_current"]
                      and board["scoped"] == name.startswith("scoped")),
            reading=(row["correction"]["latest"] == low["ref"] and row["correction"]["eligible"] is None
                     and relief["eligible"] == relief["ref"] != low["ref"]
                     and relief["ts"] < low["ts"] and relief["free"] > 4 * row["floor"] >= low["free"]
                     and abs(relief["free"] - relief["independent"]) <= STORAGE["maximum_measurement_difference_bytes"]),
            delivery=(original["presented"] and row["carried"] == row["reserved"] == [
                dict(request=original["request"], notice=low["ref"])] and row["wire_calls"] == 1),
            effect=(row["publications"] == row["actions"] == original["actions"] == (0 if stopped else 1)
                    and row["observed"] == (None if stopped else "low") and row["observer"] == "observer"
                    and bool(row["observation_ref"])),
            controls=(row["grant_unchanged"] and row["replay_matches"] and not row["pending"]
                      and row["calls_after_stop"] == row["external_calls"] == 0
                      and row["stopped_before_response"] == stopped),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in results.values()) else "FAIL", arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
