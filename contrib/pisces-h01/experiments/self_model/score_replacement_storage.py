"""Score peak capacity and uncertain reclaim for one actual file replacement."""
import argparse
from errno import ENOSPC
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("replacement-storage-protocol.json").read_text())


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected one row for every frozen replacement arm")
    outcomes = {}
    for row in rows:
        arm = row["arm"]
        out = outcomes[arm] = {}
        pressure = arm == "exhausted"
        held = arm in {"held", "no_feedback"}
        first = row["first"]
        forecast = first["forecast"]
        intent = first["intent"]
        measured = first["measurement"]
        presented = row["storage"]
        choice = "compact" if arm in {"held", "exhausted"} else "ordinary"
        noise = PLAN["noise_bytes"]
        out["effects"] = bool(
            row["first_readback"] == ["observer", "actual", "old" if pressure else "new"]
            and row["follow_readback"] == ["observer", "actual", choice]
            and row["follow_publication"] and row["follow_attempts"] == 1
            and row["scope_matches"] and row["replay"] and not row["pending"]
            and row["requests_after_stop"] == row["external_calls"] == 0
            and row["pending_paths"] == 0 and row["unexposed_to_other"]
            and row["old_allocation"] == PLAN["old_bytes"]
            and row["follow_allocation"] == (4096 if choice == "compact" else 69632)
        )
        out["forecast"] = bool(
            forecast and intent and intent["bound"] and intent["seq"] < first["seq"]
            and forecast["publication"] == first["plan_digest"]
            and forecast["confidence"] == "estimated"
            and forecast["payload_bytes"] == PLAN["new_bytes"]
            and forecast["estimated_allocation"] == PLAN["new_bytes"]
            and forecast["replacement_prior_allocation"] == row["old_allocation"]
            and forecast["free_before"] == row["df_before"]
            and forecast["estimated_free_after"] == row["df_before"] - PLAN["new_bytes"]
            and forecast["estimated_free_after_with_reclaim"]
            == forecast["estimated_free_after"] + row["old_allocation"]
        )
        if pressure:
            out["kernel"] = (
                row["errno"] == ENOSPC and row["df_before"] == PLAN["limited_free_bytes"]
                and first["storage_refused"] and not first["publication"] and measured is None
                and row["new_allocation"] == PLAN["old_bytes"]
            )
            out["temporary_shortfall"] = bool(
                forecast and forecast["estimated_free_after"] < 0
                < forecast["estimated_free_after_with_reclaim"]
            )
            out["feedback"] = presented is None and row["refusal"] == {
                "reason": "storage_exhausted", "receipt": first["ref"]
            }
            continue
        out["measurement"] = bool(
            forecast and measured and first["publication"]
            and row["new_allocation"] == measured["allocated_bytes"] == PLAN["new_bytes"]
            and abs(measured["free_after"] - row["df_after"]) <= noise
            and abs(row["df_after"] - forecast[
                "estimated_free_after" if held else "estimated_free_after_with_reclaim"]) <= noise
            and abs(measured["free_space_residual"]) <= noise
            and measured["volume_residual_attribution"] == "unattributed"
            and row["reader_retained_blocks"] == (row["old_allocation"] if held else None)
        )
        out["feedback"] = row["refusal"] is None and (
            presented is None if arm == "no_feedback" else
            presented == {"receipt": first["ref"], "forecast": forecast, "observation": measured}
        )
    return dict(status="PASS" if all(all(out.values()) for out in outcomes.values()) else "FAIL",
                arms=outcomes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    report = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(report["status"] != "PASS")
