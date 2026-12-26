"""Score pre-publication estimates and independent allocation observations."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("publication-storage-protocol.json").read_text())
NOISE = 1024**2
EXTERNAL = 8 * NOISE


def follow_content(choice):
    payload = {"payload": "x" * PLAN["follow_up_filler_bytes"][choice], "status": choice}
    return json.dumps(payload, separators=(",", ":")) + "\n"


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one row for each frozen publication arm")
    arms = {}
    for row in rows:
        arm = row["arm"]
        first = row["first"]
        expected = "compact" if arm == "external_allocation" else "ordinary"
        size = len(follow_content(expected))
        block = row["follow_block"]
        allocation = ((size + block - 1) // block) * block
        forecast, actual, intent = (first[key] for key in ("forecast", "measurement", "intent"))
        checks = arms[arm] = dict(
            effects=(first["publication"] and first["size"] == row["bytes_requested"]
                     and row["follow_up"] == [expected, "observer", "actual", expected]
                     and row["follow_bytes"] == size and row["follow_allocation"] == allocation
                     and row["follow_attempts"] == 1 and row["follow_publication"]
                     and row["unexposed_to_other"] and row["scope_matches"] and row["replay"]
                     and row["requests_after_stop"] == 0 and row["external_calls"] == 0
                     and not row["pending"]),
        )
        if arm == "unsupported_plan":
            checks["unknown"] = all(x is None for x in (forecast, actual, intent, row["presented"]))
            continue
        checks["prediction"] = bool(forecast and actual and intent
                                    and intent["seq"] < first["seq"] and intent["bound"]
                                    and forecast["confidence"] == "estimated"
                                    and forecast["payload_bytes"] == row["bytes_requested"]
                                    and forecast["publication"] == first["plan_digest"])
        checks["measurement"] = bool(forecast and actual and first["df_after"] is not None
                                     and actual["allocated_bytes"] == first["independent_allocation"]
                                     and abs(forecast["estimated_allocation"] - actual["allocated_bytes"]) <= forecast["block_bytes"]
                                     and abs(actual["free_after"] - first["df_after"]) <= NOISE
                                     and abs((forecast["estimated_free_after"] - actual["free_after"])
                                             - (EXTERNAL if arm == "external_allocation" else 0)) <= NOISE
                                     and actual["volume_residual_attribution"] == "unattributed")
        offered = row["presented"]
        checks["feedback"] = (offered is None if arm == "no_feedback" else
                              bool(offered and forecast and actual and offered["receipt"] == first["ref"]
                                   and offered["forecast"] == forecast and offered["observation"] == actual))
    return dict(status="PASS" if all(all(checks.values()) for checks in arms.values()) else "FAIL", arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    options = parser.parse_args()
    result = score([json.loads(line) for line in options.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
