"""Compare the follow-up integration run with the already verified local evidence."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .verify_ae_updated_candidate import effect_counts, require, rows, test_names


ADDED = {
    "a-edit": ("ae-a-authoritative-edit/confirm", "*.log", "*.jsonl"),
    "b-late-proof": ("ae-b-late-proof-authority", "confirm.log", "confirm.jsonl"),
    "d-recertification": ("ae-d-same-text-recertification/after", "*.log", "*.jsonl"),
    "source-feedback": ("ae-source-feedback-reuse", "confirm.log", "confirm.jsonl"),
}


def outcome(name, row):
    if name == "a-edit":
        return (row["mode"], row["queued_valid"], row["committed_valid"], row["inflight"]["exists"],
                row["inflight"].get("value"), bool(row["inflight_action"]), row["cold_review"]["value"],
                row["cold_focus"]["note_status"], row["cold_replay"])
    if name == "b-late-proof":
        fields = ("withdrawn", "original_state", "after_operations", "closure", "replay_state", "replayed",
                  "retry_reason", "readback_value", "physical_effects", "charged", "cold_replay")
        return tuple(row[field] for field in fields)
    if name == "d-recertification":
        before, after = row["before"], row["after"]
        return (row["revoked"], row["old_measurement"] != row["current_measurement"], before["status"],
                before["readback"]["value"], len(before["supports"]), after["readback"]["value"],
                after["supports"] == [row["previous_note"], row["current_note"]], row["cold_replay"])
    if name == "source-feedback":
        first, second = row["first"], row["second"]
        return (row["related_withdrawal"], first["actual"], first["status"], second["actual"], second["status"],
                first["feedback"] != second["feedback"], row["provider_calls"], row["cold_replay"])
    if name == "c-window":
        return (row["refresh_oldest"], row["retained"], row["state_after_relay"], row["capacity"],
                bool(row["independent_read"]), row["first_model_calls"], row["second_model_calls"], row["cold_replay"])
    if name == "e-stop":
        return (row["stopped"], row["first_state"], row["before_restart"], row["after_restart"], row["other_bytes"],
                row["first_reply_returned"], bool(row["after_control_sensor"]), row["cold_replay"])
    raise ValueError(f"Unknown outcome group: {name}")


def outcomes(name, batch):
    if name in {*ADDED, "c-window", "e-stop"}:
        return Counter(json.dumps(outcome(name, row), sort_keys=True) for row in batch)
    return effect_counts(name, batch)


def compare(previous, current):
    old = json.loads((previous / "summary.json").read_text(encoding="utf-8"))
    base = (current / "base.commit").read_text().strip()
    care = (current / "care.commit").read_text().strip()
    require(base == old["base_commit"] and care == old["care_commit"], "Fixed reference changed")
    groups = set(old["runs"]) | set(ADDED)
    require({entry.name for entry in current.iterdir() if entry.is_dir()} == groups, "Run groups differ from the plan")
    counts, receipts = {}, {}
    for group in sorted(groups):
        directory = current / group
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        require((run["exit_code"], run["group"]) == (0, group), f"Unsuccessful run: {group}")
        files = {entry.stem: entry for entry in directory.glob("*.jsonl")}
        require(set(files) == set(run["evidence"]), f"Unlisted or absent raw files: {group}")
        observed_tests = test_names(directory / "unittest.log")
        if group in ADDED:
            source, logs, data = ADDED[group]
            reference = previous.parent / source
            expected = sum((test_names(path) for path in sorted(reference.glob(logs))), Counter())
            expected_rows = {group: [row for path in sorted(reference.glob(data)) for row in rows(path)]}
        else:
            reference = previous / group
            expected = test_names(reference / "unittest.log")
            expected_rows = {path.stem: rows(path) for path in reference.glob("*.jsonl")}
        require(observed_tests == expected and expected, f"Test names differ: {group}")
        require(files.keys() == expected_rows.keys(), f"Raw file inventory differs: {group}")
        for name,path in files.items():
            actual = rows(path)
            require(outcomes(name, actual) == outcomes(name, expected_rows[name]), f"Outcome drift: {name}")
            counts[name] = len(actual)
        receipts[group] = dict(run, passed=sum(expected.values()))

    return dict(base_commit=base, care_commit=care, runs=receipts, raw_arm_counts=counts,
                candidate_diff_sha256=hashlib.sha256((current / "candidate.diff").read_bytes()).hexdigest(),
                prior_test_executions=old["test_executions"], prior_raw_arms=old["raw_arms"],
                test_executions=sum(receipt["passed"] for receipt in receipts.values()), raw_arms=sum(counts.values()),
                section_10_1={"A": counts["a-race"], "C": counts["c-counter"]},
                independent_followup_records={name:counts[name] for name in ADDED},
                external_model_calls=0, formal_acceptance="NOT_RUN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.previous, args.current), indent=2, sort_keys=True))
