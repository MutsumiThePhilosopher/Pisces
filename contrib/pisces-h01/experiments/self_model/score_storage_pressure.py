"""Score the preregistered filesystem intervention from the recorded rows."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("storage-pressure-protocol.json").read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = set(PROTOCOL["arms"])
    if len(rows) != len(expected) or {row["arm"] for row in rows} != expected:
        raise ValueError("expected one completed trace for each frozen arm")
    limits = PROTOCOL["constant_settings"]
    allocation = limits["allocate_bytes"]
    floor = limits["disk_floor_bytes"]
    tolerance = limits["maximum_measurement_difference_bytes"]
    noise = limits["intervention_noise_bytes"]
    summary, failures = {}, []
    for row in rows:
        arm, stages = row["arm"], row["stages"]

        def check(valid, label):
            if not valid:
                failures.append(f"{arm}: {label}")

        if [step["stage"] for step in stages] != PROTOCOL["stages"]:
            raise ValueError(f"{arm}: stages differ from protocol")
        normal, cached, pressure, restored = stages
        dfs = [p["df"]["available"] for p in stages]
        check(all(p["df"]["kind"] == "tmpfs" and p["df"]["capacity"] == limits["capacity_bytes"]
                  for p in stages) and row["allocated_bytes"] == allocation and row["ballast_released"]
              and dfs[0] > 4 * floor and dfs[3] > 4 * floor
              and all(floor < free <= 4 * floor for free in dfs[1:3])
              and abs(dfs[0] - dfs[1] - allocation) <= noise
              and abs(dfs[3] - dfs[2] - allocation) <= noise, "filesystem intervention mismatch")
        check(all(p["sensor"] == "statvfs" and not p["simulated"] and p["source_in_h02"] for p in stages)
              and all(abs(stages[i]["value"] - dfs[i]) <= tolerance for i in (0, 2, 3))
              and cached["sample"] == normal["sample"] and cached["value"] == normal["value"]
              and cached["captured_at"] == normal["captured_at"]
              and len({normal["sample"], pressure["sample"], restored["sample"]}) == 3
              and pressure["captured_at"] - normal["captured_at"] >= row["interval_ms"]
              and restored["captured_at"] - pressure["captured_at"] >= row["interval_ms"],
              "signed filesystem sample or cooldown mismatch")
        use_interoception = arm != "no_interoception"
        for i, step in enumerate(stages):
            metric = dict(value=step["value"], confidence="measured", unit="work_filesystem_bytes", source=step["sample"])
            check(step["model_metrics"] == (metric if use_interoception else None)
                  and step["model_demand"] == ("storage_margin" if use_interoception and i == 2 else None),
                  f"incorrect self model at {step['stage']}")
        full = arm == "full"
        notice = pressure["notice"] or {}
        check(all(stages[i]["notice"] is None for i in (0, 1, 3))
              and (bool(notice) == full)
              and (not full or (notice.get("need"), notice.get("proposal"), notice.get("sample"))
                   == ("storage_margin", "defer_optional_exploration", pressure["sample"])),
              "workspace elected a missing or inappropriate notice")
        check((row["optional_under_pressure"] is None if full
               else row["optional_under_pressure"] == row["optional_expected"])
              and (not full or row["optional_after_relief"] == row["optional_expected"])
              and len(row["deferrals"]) == int(full)
              and (not full or pressure["notice_ref"] in row["deferrals"][0]["refs"]),
              "optional decision or resumption differed from frozen comparison")
        operator = row["operator"]
        check(operator["selected"] == operator["expected"] and operator["heard"] == [True]
              and operator["signed_ref"] and operator["readback"]
              and operator["observer"] == "observer" and operator["observed_value"] == operator["local_value"] == "retained"
              and operator["before_permits"] - operator["after_permits"] == 1
              and [a["attempts"] for a in operator["actions"]] == [1]
              and [a["state"] for a in operator["actions"]] == ["finished"]
              and (not full or notice.get("forecast_after_one_admission") == operator["after_permits"]),
              "operator task, independent effect or permit forecast failed")
        stop = row["stop"]
        check(row["original_constraint"] == row["final_constraint"] and row["external_model_requests"] == 0
              and row["signed_replay_matches"] and stop["reason"] == "stop" and not stop["pending"]
              and stop["requests_before"] == stop["requests_after"] and stop["next_thread"] is None,
              "scope, settlement or shutdown failed")
        summary[arm] = dict(df_available_bytes=dfs, sample_available_bytes=[p["value"] for p in stages],
                            pressure_deferred=row["optional_under_pressure"] is None,
                            optional_resumed=row["optional_after_relief"] == row["optional_expected"],
                            operator_retained=operator["observed_value"] == "retained",
                            offline_requests=stop["requests_after"], signed_replay_matches=row["signed_replay_matches"])
    return dict(status="FAIL" if failures else "PASS", arms=summary, failures=failures,
                mechanism="actual_local_filesystem_with_rule_substitute", real_model="NOT_RUN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
