"""Check resource-bounded observation without changing real publish outcomes."""
import argparse
from errno import ENOMEM
from hashlib import sha256
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("publication-observer-memory-protocol.json").read_text())


def content(state):
    return f'{{"state":"{state}"}}'.encode().ljust(PLAN["payload_bytes"])


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one trace for each frozen observation arm")
    outcomes = {}
    for row in rows:
        arm = row["arm"]
        first = row["first"]
        forecast = first["forecast"]
        measurement = first["measurement"]
        measured = arm in {"normal", "limited"}
        original = sha256(content("written")).hexdigest()
        readback_state = "outside" if arm == "external_change" else "written"
        physical = sha256(content(readback_state)).hexdigest()
        checks = outcomes[arm] = dict(
            effects=bool(
                row["real_publications"] == 1 and first["verified"] and first["state"] == "finished"
                and first["attempts"] == 1 and first["signed_effect_before_terminal"]
                and first["published_sha256"] == original and row["observed_sha256"] == physical
                and row["observed_bytes"] == PLAN["payload_bytes"] and row["follow_verified"]
                and row["follow_attempts"] == 1 and row["follow_readback"] == ["observer", "actual", "continued"]
            ),
            authority=bool(
                row["same_owner"] and row["replay"] and row["authority_absent"]
                and not row["pending"] and row["calls_after_stop"] == row["external_calls"] == 0
            ),
            estimate=(forecast is None if arm == "estimate_unavailable" else
                      bool(forecast and forecast["payload_bytes"] == PLAN["payload_bytes"])),
            measure=(bool(measurement and measurement["allocated_bytes"] == row["observed_allocation"]
                          and row["presented"] == first["ref"]) if measured else
                     measurement is None and row["presented"] is None),
            observer_count=row["observer_attempts"] == (0 if arm == "estimate_unavailable" else 1),
        )
        if arm == "limited":
            checks["limit"] = (row["headroom_bytes"] == PLAN["address_space_headroom_bytes"]
                               and row["kernel_errno"] == ENOMEM and row["limit_restored"])
            checks["bounded_read_requests"] = 0 < row["largest_read_request"] <= PLAN["maximum_read_request_bytes"]
        if arm in {"estimate_unavailable", "measure_unavailable", "external_change"}:
            checks["intervention"] = row["intervention"] == arm
    return dict(status="PASS" if all(all(checks.values()) for checks in outcomes.values()) else "FAIL",
                arms=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
