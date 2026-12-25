"""Check the merged candidate against the previous 95-test integration run."""

import argparse
import hashlib
import json
from pathlib import Path

from .verify_ae_followups import outcomes
from .verify_ae_updated_candidate import require, rows, test_names


SENSING_TESTS = {
    "test_real_event_time_and_unstamped_gap (experiments.cd.native_ae_e_device_event_time.DeviceEventTime.test_real_event_time_and_unstamped_gap)",
    "test_latest_focus_with_same_window_redraw (experiments.cd.native_ae_e_focus_and_screen.FocusAndScreen.test_latest_focus_with_same_window_redraw)",
}


def event_time(row):
    first, last = row["samples"]
    gap = row["gap"]
    return (
        row["cold_replay"] and row["model_calls"] == 2
        and set(gap) == {"generation", "kind", "sequence"} and gap["kind"] == "gap"
        and first["seq"] < gap["sequence"] < last["seq"]
        and int(first["source"]) < int(last["source"])
        and all(item["source"] == item["journal_time"] == item["wire_time"] for item in (first, last))
    )


def same_event(signed, raw):
    return (
        signed["generation"], signed["kind"], signed["window"], signed["sequence"], signed["time_monotonic_ns"]
    ) == (
        raw["generation"], raw["kind"], raw["window"], raw["seq"], str(raw["time_monotonic_ns"])
    )


def focus_and_screen(row):
    focus, screen = row["merged_records"]
    source = row["merged_source"]
    control = row["control_record"]
    return (
        row["cold_replay"] and row["model_calls"] == 2
        and [item["kind"] for item in source] == ["focus", "focus", "focus", "screen"]
        and source[-2]["window"] == source[-1]["window"]
        and same_event(focus, source[-2]) and focus["focus_epoch"] == row["merged_epoch"]
        and same_event(screen, source[-1]) and screen["revision"] == source[-1]["revision"]
        and same_event(control, row["control_source"]) and control["focus_epoch"] == row["control_epoch"]
    )


def compare(previous, current):
    baseline = json.loads((previous / "summary.json").read_text(encoding="utf-8"))
    rebuild = json.loads((current / "reconstruction.json").read_text(encoding="utf-8"))
    base = (current / "base.commit").read_text().strip()
    care = (current / "care.commit").read_text().strip()
    diff = hashlib.sha256((current / "candidate.diff").read_bytes()).hexdigest()
    require((base, care) == (baseline["base_commit"], baseline["care_commit"]), "Fixed reference changed")
    require((base, diff) == (rebuild["base_commit"], rebuild["candidate_diff_sha256"]), "Reconstruction differs")
    expected_groups = set(baseline["runs"]) | {"e-sensing"}
    require({path.name for path in current.iterdir() if path.is_dir()} == expected_groups, "Run groups differ")

    counts, runs = {}, {}
    for group in sorted(expected_groups):
        directory = current / group
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        require((run["group"], run["exit_code"]) == (group, 0), f"Unsuccessful run: {group}")
        names = test_names(directory / "unittest.log")
        results = {path.stem: rows(path) for path in directory.glob("*.jsonl")}
        require(results.keys() == set(run["evidence"]), f"Raw file inventory differs: {group}")
        if group == "e-sensing":
            require(names.keys() == SENSING_TESTS and sum(names.values()) == 2, "Desktop sensing test inventory differs")
            checks = {"e-event-time": event_time, "e-focus-screen": focus_and_screen}
            require(results.keys() == checks.keys(), "Desktop sensing record inventory differs")
            for name, check in checks.items():
                require(len(results[name]) == 1 and check(results[name][0]), f"Outcome differs: {name}")
        else:
            reference = previous / group
            expected = {path.stem: rows(path) for path in reference.glob("*.jsonl")}
            require(names == test_names(reference / "unittest.log"), f"Test inventory differs: {group}")
            require(results.keys() == expected.keys(), f"Raw record inventory differs: {group}")
            for name, batch in results.items():
                require(outcomes(name, batch) == outcomes(name, expected[name]), f"Outcome differs: {name}")
        require(not counts.keys() & results.keys(), f"Duplicate raw file names in {group}")
        counts.update({name: len(batch) for name, batch in results.items()})
        runs[group] = dict(run, passed=sum(names.values()))

    tests = sum(run["passed"] for run in runs.values())
    arms = sum(counts.values())
    require((tests, arms) == (97, 68), "Unexpected integrated denominators")
    require((counts["a-race"], counts["c-counter"]) == (6, 2), "Unexpected §10.1 denominators")
    return dict(base_commit=base, care_commit=care, candidate_diff_sha256=diff, runs=runs, raw_arm_counts=counts,
                test_executions=tests, raw_arms=arms, section_10_1={"A": 6, "C": 2},
                prior_test_executions=baseline["test_executions"], prior_raw_arms=baseline["raw_arms"],
                external_model_calls=0, formal_acceptance="NOT_RUN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.previous, args.current), indent=2, sort_keys=True))
