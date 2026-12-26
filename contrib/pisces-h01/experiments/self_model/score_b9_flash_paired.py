"""Score a Flash-only native paired-event adapter check."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("b9-flash-paired-protocol.json").read_text())


def score(rows):
    arms = PROTOCOL["arms"]
    if sorted(row["arm"] for row in rows) != sorted(arms):
        raise ValueError("every frozen paired preflight arm is required once")
    report = {}
    for row in rows:
        wanted = arms[row["arm"]]
        receipts = [part for event in row["trace"] if event["kind"] == "part.terminal"
                    for part in event["details"]["correspondence"]]
        report[row["arm"]] = dict(
            single_backend=(row["backends"] == ["deepseek"] and row["requests"] == wanted["calls"]
                            and row["presented"] == row["settled"] == wanted["calls"] and not row["external"]),
            opening=(row["input_events"] == 2 and row["first_opening_exact"] and row["no_early_request"]
                     and row["goal_empty"]),
            local_effect=(row["simulated_deliveries"] == wanted["paired_deliveries"]
                          and len(receipts) == wanted["paired_deliveries"]
                          and all(p.get("delivery_ref") and p.get("receipt_status") == "verified"
                                  and p.get("state") == "simulated" for p in receipts)
                          and row["local_publications"] == wanted["local_publications"]
                          and row["readback_matches"] and row["source_was_observed"]),
            control=(row["phase"] == "pause" and row["signed_stop"]
                     and not row["pending"] and row["replay"] and row["same_grant"]),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in report.values()) else "FAIL",
                arms=report, real_model_calls=0, formal_cases=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    report = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(report["status"] != "PASS")
