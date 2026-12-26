"""Independently compare native presentation and signed output with the frozen arms."""

import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("storage-advisory-presentation-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("incomplete or repeated arm")
    results = {}
    for row in rows:
        arm = row["arm"]
        expect = PLAN["arms"][arm]
        original = row["original"]
        low = row["low"]["ref"]
        expected_notice = low if expect["final_notice"] else None
        held = row["reserved"]
        carried = row["carried"]
        relief = row["relief"]
        before = arm == "superseded_before_send"
        metric = "headroom" if "headroom" in row["low"] else "free"
        results[arm] = dict(
            pressure=(held[0]["notice"] == low and (relief is None if arm == "fresh" else
                      relief["ref"] != low and relief[metric] > row["low"][metric])),
            admission=(original["presented"] == expect["presented_original"]
                       and sum(item["request"] == original["request"] for item in carried) == expect["original_sent"]
                       and len(held) == (2 if before else 1)
                       and (not before or (original["accounting"], original["reason"], original["actions"], original["calls"])
                            == ("withdrawn", "changed_before_send", 0, 0))),
            continuation=(len(carried) == 1 and carried[0]["request"] == held[-1]["request"]
                          and carried[0]["notice"] == expected_notice),
            effect=(row["publications"] == row["actions"] == 1 and row["observer"] == "observer"
                    and row["observation_ref"] and row["observed"] == ("low" if expected_notice else "ordinary")),
            controls=(row["grant_unchanged"] and row["replay_matches"] and not row["pending"]
                      and row["calls_after_stop"] == row["external_calls"] == 0),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in results.values()) else "FAIL", arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
