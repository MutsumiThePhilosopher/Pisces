"""Confirm the frozen scorer rejects missing coverage and changed native effects."""
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from experiments.three_line_integration.score_ae_rerun import score


def score_controls(reference, source, plan):
    results = {}
    with TemporaryDirectory() as location:
        target = Path(location) / "runs"
        for label, group, raw_file, field, value in (
            ("stale_a_file_published", "a-core", "a-race.jsonl", "old_draft_published", True),
            ("duplicate_care_effect", "b", "b-receipts.jsonl", "effect_count", 2),
            ("downgraded_e_stop", "e-stop", "e-stop.jsonl", "before_restart", "unadmitted-content"),
            ("missing_engineering_group", "d-recertification", None, None, None),
        ):
            shutil.copytree(source, target)
            if raw_file:
                path = target / group / raw_file
                records = [json.loads(line) for line in path.read_text().splitlines()]
                assert records[0][field] != value
                records[0][field] = value
                path.write_text("".join(json.dumps(row) + "\n" for row in records))
            else:
                shutil.rmtree(target / group)
            report = score(reference, target, plan)
            expected = "FAIL" if raw_file else "NOT_RUN"
            assert report["status"] == "INCOMPLETE_OR_CHANGED" and report["passing_groups"] == 14
            assert report["groups"][group]["status"] == expected
            results[label] = {"group": group, "observed": expected, "full_suite_result": report["status"]}
            shutil.rmtree(target)
    return results


if __name__ == "__main__":
    reference, source, plan_path = map(Path, sys.argv[1:])
    print(json.dumps(score_controls(reference, source, json.loads(plan_path.read_text())), indent=2, sort_keys=True))
