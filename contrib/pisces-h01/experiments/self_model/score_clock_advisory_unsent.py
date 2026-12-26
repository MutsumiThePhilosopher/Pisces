"""Verify a signed zero-call withdrawal when H03 drops an unsent advisory."""
import argparse
import json
from pathlib import Path

from .score_soma_clock_rollback import STORAGE


PLAN = json.loads(Path(__file__).with_name("clock-advisory-unsent-protocol.json").read_text())


def score(rows):
    if sorted(row["variant"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected each frozen arm once")
    results = {}
    for row in rows:
        name = row["variant"]
        stopped = name == "scoped_stop"
        board, original = row["reelection"], row["original"]
        low, relief = row["low"], row["relief"]
        reserved, carried = row["reserved"], row["carried"]
        results[name] = dict(
            election=(board["previous"] != board["current"]
                      and board["selected_before"] == [board["advisory"]]
                      and not board["selected_after"] and not board["advisory_current"]
                      and board["scoped"] == name.startswith("scoped")),
            reading=(row["correction"]["latest"] == low["ref"] and row["correction"]["eligible"] is None
                     and relief["eligible"] == relief["ref"] != low["ref"]
                     and relief["ts"] < low["ts"] and relief["free"] > 4 * row["floor"] >= low["free"]
                     and abs(relief["free"] - relief["independent"]) <= STORAGE["maximum_measurement_difference_bytes"]),
            withdrawal=(reserved[0] == dict(request=original["request"], notice=low["ref"])
                        and not original["presented"] and original["actions"] == 0
                        and (stopped or (original["accounting"], original["reason"], original["calls"])
                             == ("withdrawn", "changed_before_send", 0))),
            continuation=(len(reserved) == (1 if stopped else 2) and row["wire_calls"] == (0 if stopped else 1)
                          and ((not carried) if stopped else (reserved[-1]["notice"] is None and carried == reserved[1:]
                              and reserved[-1]["request"] != original["request"]))),
            scheduler=(row["resumed"] is None if stopped else
                       bool(row["resumed"] and row["resumed"]["ref"]
                            and row["resumed"]["kind"] == "focus.arbitration"
                            and row["resumed"]["thread"] == row["thread"])),
            effect=(row["publications"] == row["actions"] == (0 if stopped else 1)
                    and row["observed"] == (None if stopped else "ordinary") and row["observer"] == "observer"
                    and bool(row["observation_ref"])),
            controls=(row["grant_unchanged"] and row["replay_matches"] and not row["pending"]
                      and row["permits_used"] == row["mirror_permits_used"] == len(reserved)
                      and row["calls_after_stop"] == row["external_calls"] == 0
                      and row["stopped_before_response"] == stopped),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in results.values()) else "FAIL", arms=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args=parser.parse_args()
    result=score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
