"""Compare a new integration checkout with the prior synthetic A–E engineering batch."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from .verify_ae_followups import outcomes
from .verify_ae_sensing import event_time, focus_and_screen
from .verify_ae_updated_candidate import require, rows, test_names


REFERENCE = "1a336db91ef555bb0bf9a9565ba93dda702584b9c1b96ce8d350a3ba502d14a0"
SENSING = {"e-event-time": event_time, "e-focus-screen": focus_and_screen}


def compare(reference, current):
    published = (reference / "summary.json").read_bytes()
    require(sha256(published).hexdigest() == REFERENCE, "Unexpected reference summary")
    before = json.loads(published)
    require((current / "care.commit").read_text().strip() == before["care_commit"], "Care R6 differs")
    candidate = (current / "candidate.commit").read_text().strip()
    require(re.fullmatch(r"[a-f0-9]{40}", candidate), "Candidate commit is not pinned")
    require(not ({item.name for item in current.iterdir() if item.is_dir()} - before["runs"].keys()),
            "Unexpected run group")
    groups = {}
    for group, prior_run in sorted(before["runs"].items()):
        folder = current / group
        if not (folder / "run.json").is_file():
            groups[group] = dict(status="NOT_RUN", expected_tests=prior_run["passed"])
            continue
        run = json.loads((folder / "run.json").read_text())
        require(run["group"] == group and run["tests"] == prior_run["tests"], "Test entry points differ")
        prior = reference / group
        expected = {path.stem: rows(path) for path in prior.glob("*.jsonl")}
        observed = {path.stem: rows(path) for path in folder.glob("*.jsonl")}
        matches, differences = [], []
        for name, original in sorted(expected.items()):
            actual = observed.get(name, [])
            if name in SENSING:
                match = len(actual) == len(original) == 1 and SENSING[name](original[0]) and SENSING[name](actual[0])
            else:
                match = outcomes(name, actual) == outcomes(name, original)
            (matches if match else differences).append(name)
        prior_names = test_names(prior / "unittest.log")
        checked_names = test_names(folder / "unittest.log") if run["exit_code"] == 0 else Counter()
        missing = list((prior_names - checked_names).elements())
        added = list((checked_names - prior_names).elements())
        stable = (not missing and not differences and observed.keys() == expected.keys() == set(run["evidence"]))
        groups[group] = dict(status="PASS" if stable else "FAIL", expected_tests=prior_run["passed"],
                             exit_code=run["exit_code"], passed_tests=sum(checked_names.values()),
                             missing_reference_tests=missing, additional_tests=added,
                             raw_arm_counts={name: len(batch) for name, batch in observed.items()},
                             matching_effects=matches, differing_effects=differences,
                             wall_seconds=run["wall_seconds"], user_cpu_seconds=run["user_cpu_seconds"],
                             system_cpu_seconds=run["system_cpu_seconds"])
    all_matched = all(group["status"] == "PASS" for group in groups.values())
    return dict(status="PASS" if all_matched else "INCOMPLETE_OR_CHANGED", candidate_commit=candidate,
                care_commit=before["care_commit"], reference_summary_sha256=REFERENCE, groups=groups,
                expected_test_executions=before["test_executions"], expected_raw_arms=before["raw_arms"],
                external_model_calls=0, formal_acceptance="NOT_RUN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    report = compare(args.reference, args.current)
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(report["status"] != "PASS")
