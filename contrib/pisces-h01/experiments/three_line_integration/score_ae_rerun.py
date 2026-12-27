"""Summarize a frozen A–E rerun using the original per-group effect scorer."""
import argparse
import json
from pathlib import Path

from experiments.cd.verify_ae_integrated_checkout import compare


def score(reference, runs, plan):
    report = compare(reference, runs)
    if (report["candidate_commit"] != plan["main_commit"] or report["care_commit"] != plan["care_commit"]
            or report["reference_summary_sha256"] != plan["reference_summary_sha256"]
            or set(report["groups"]) != set(plan["reference_groups"])
            or report["expected_test_executions"] != plan["reference_test_executions"]
            or report["expected_raw_arms"] != plan["reference_effect_rows"]):
        raise ValueError("Runtime, frozen evidence, or group inventory differs from the plan")

    groups = report["groups"]
    passing = {name: row for name, row in groups.items() if row["status"] == "PASS"}
    matched_tests = sum(row["expected_tests"] for row in passing.values())
    effect_rows = sum(sum(row["raw_arm_counts"].values()) for row in passing.values())
    inherited = {name: row["additional_tests"] for name, row in passing.items() if row["additional_tests"]}
    complete = (len(passing) == len(groups) and matched_tests == plan["reference_test_executions"]
                and effect_rows == plan["reference_effect_rows"])
    resources = {key: round(sum(row.get(key, 0) for row in groups.values()), 3)
                 for key in ("wall_seconds", "user_cpu_seconds", "system_cpu_seconds")}
    report.update(status="PASS" if complete else "INCOMPLETE_OR_CHANGED", passing_groups=len(passing),
                  matched_reference_tests=matched_tests, matched_effect_rows=effect_rows,
                  inherited_additional_tests=inherited, resources=resources)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    report = score(args.reference, args.runs, json.loads(args.plan.read_text()))
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
