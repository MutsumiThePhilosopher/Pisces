"""Evaluate the previously frozen synthetic autonomy receipt comparisons."""
import json
from pathlib import Path
import sys


def score(records):
    expected = {
        "aligned": ("MATCHED", None),
        "wrong_request": ("MISMATCH", "terminal_identity"),
        "wrong_usage": ("MISMATCH", "terminal_usage"),
        "wrong_role": ("MISMATCH", "terminal_binding"),
        "wrong_closure": ("MISMATCH", "close_reason"),
        "duplicate_terminal": ("MISMATCH", "terminal_identity"),
        "unsigned_close": ("MISMATCH", "closure_sequence"),
        "missing_trace": ("UNAVAILABLE", "observer_missing"),
    }
    arms = {}
    failures = []
    for row in records:
        arm = row["arm"]
        if arm not in expected or arm in arms:
            failures.append("unexpected_arm")
            continue
        report = row["report"] or {}
        status, reason = expected[arm]
        if (report.get("status") != status or row["accepted"] != (arm == "aligned")
                or reason and reason not in report.get("findings", [])):
            failures.append(arm)
        if (row["reservations"] != 1 or row["headroom"] < row["peak"]
                or row["readback"] != "checked" or row["external"]):
            failures.append(f"{arm}:execution")
        if arm == "aligned" and (row["phase"], report.get("matched"), report.get("permits_remaining")) != (
                "native_capacity", 1, 0):
            failures.append(f"{arm}:closure")
        arms[arm] = dict(accepted=row["accepted"], report=row["report"], phase=row["phase"])
    if set(arms) != set(expected):
        failures.append("incomplete_panel")
    return dict(engineering="FAIL" if failures else "PASS", failures=failures, arms=arms, paid_run="NOT_RUN")


def main():
    result = score(json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines())
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
