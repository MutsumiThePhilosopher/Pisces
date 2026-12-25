"""Verify the updated A–E replay against the previous frozen integration run."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


EFFECT_FIELDS = {
    "a-board": ("scoped", "related_withdrawal", "actual"),
    "a-race": ("boundary", "related", "archive_results", "old_draft_published", "source_type", "actions"),
    "a-recall": ("common", "related_withdrawal", "actual"),
    "a-scope": ("draft_published", "independent_measurements_retained", "other_thread_excluded"),
    "b-inquiry": ("mode", "action_status", "drafts", "questions"),
    "b-receipts": ("variant", "effect_count"),
    "b-target": ("strategy", "same_text", "accepted_effect_keys", "target_closed_before_effect"),
    "d-twohop": ("hops", "correct_destination", "route"),
    "e-workflows": ("case", "final_file", "requests", "independent_saves", "terminal"),
}


def require(condition, description):
    if not condition:
        raise ValueError(description)


def test_names(path):
    log = path.read_text(encoding="utf-8")
    names = Counter(re.findall(r"^(test_\S+ \([^\n)]+\))(?= \.\.\.|$)", log, flags=re.MULTILINE))
    count = re.search(r"^Ran (\d+) tests? in ", log, flags=re.MULTILINE)
    require(count and sum(names.values()) == int(count[1]) and re.search(r"^OK$", log, flags=re.MULTILINE),
            f"Incomplete successful test log: {path}")
    return names


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def effect(name, row):
    if name == "c-counter":
        samples = tuple((x["count"], x["repeat"], x["phase"]) for x in row["samples"])
        return row["count_is_goal"], row["sensor_woke"], row["model_calls"], len(row["progress"]), samples
    if name == "c-revisions":
        states = {label: wake["state"] for label, wake in row["wake"].items()}
        return row["variant"], states, len(row["shown"]), row["provider_calls"]
    if name == "e-drift":
        counts = {name: item["count"] for name, item in row["readbacks"].items()}
        return row["scenario"], row["outcome"], row.get("stale_error"), counts
    return tuple(row[field] for field in EFFECT_FIELDS[name])


def effect_counts(name, records):
    return Counter(json.dumps(effect(name, row), sort_keys=True) for row in records)


def compare(before, current):
    old = json.loads((before / "summary.json").read_text(encoding="utf-8"))
    base = (current / "base.commit").read_text().strip()
    care = (current / "care.commit").read_text().strip()
    require(base == old["base_commit"] and care == old["care_commit"], "Pinned reference changed")
    counts, outcomes, receipts = {}, {}, {}
    extras = {"c-window": 2, "e-stop": 2}
    groups = dict.fromkeys(old["runs"], None) | extras
    require({p.name for p in current.iterdir() if p.is_dir()} == groups.keys(), "Unexpected or missing run group")
    for group, expected_extra in groups.items():
        directory = current / group
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        names = test_names(directory / "unittest.log")
        require(run["exit_code"] == 0 and run["group"] == group, f"Unsuccessful group: {group}")
        if expected_extra is None:
            require(names == test_names(before / group / "unittest.log"), f"Test inventory changed in {group}")
        else:
            require(len(names) == sum(names.values()) == expected_extra, f"Wrong extra test count: {group}")
        raw_files = {p.stem for p in directory.glob("*.jsonl")}
        require(raw_files == set(run["evidence"]), f"Unexpected or missing raw file in {group}")
        for name in sorted(raw_files):
            batch = rows(directory / f"{name}.jsonl")
            require(len(batch) == (expected_extra or old["raw_arm_counts"][name]), f"Wrong number of raw arms: {name}")
            counts[name] = len(batch)
            if name in extras:
                outcomes[name] = batch
            else:
                old_batch = rows(before / group / f"{name}.jsonl")
                require(effect_counts(name, batch) == effect_counts(name, old_batch), f"Changed existing outcome: {name}")
        receipts[group] = dict(run, passed=sum(names.values()))

    window = {row["refresh_oldest"]: row for row in outcomes["c-window"]}
    require(window.keys() == {False, True} and window[True]["retained"] and not window[False]["retained"]
            and window[True]["state_after_relay"] == "dormant" and window[False]["state_after_relay"] == "runnable"
            and all(row["cold_replay"] and row["independent_read"] for row in window.values()), "C window effect mismatch")
    stop = {row["stopped"]: row for row in outcomes["e-stop"]}
    require(stop.keys() == {False, True} and stop[True]["before_restart"] == "" and stop[False]["before_restart"] == "paired-input"
            and all(row["after_restart"] == row["before_restart"] + "fresh-followup" and row["first_reply_returned"]
                    and row["after_control_sensor"] and row["cold_replay"] for row in stop.values()), "E stop effect mismatch")

    return dict(
        base_commit=base,
        candidate_diff_sha256=hashlib.sha256((current / "candidate.diff").read_bytes()).hexdigest(),
        care_commit=care,
        prior_test_executions=old["test_executions"], inherited_compatibility_executions=old["inherited_compatibility_executions"],
        test_executions=sum(row["passed"] for row in receipts.values()), raw_arms=sum(counts.values()),
        raw_arm_counts=counts, prior_outcomes_matched=sorted(old["raw_arm_counts"]),
        section_10_1={"A": counts["a-race"], "C": counts["c-counter"]},
        new_scope=outcomes, runs=receipts, external_model_calls=0, formal_acceptance="NOT_RUN",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.previous, args.current), indent=2, sort_keys=True))
