"""Run the workspace interventions with the same local execution ledger."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from cognition import decision_for
from ledger import Ledger
from prediction_replay import NOW, event


def seed(ledger, load, *, now=NOW, measurement_age=0):
    ledger.ingest(event("note", "transit-note", {"text": "The earlier appointment was moved to a different room."},
                        subject="transit", at=now - 600))
    ledger.ingest(event("note", "calendar-note", {"text": "A second source helped recover a missed confirmation."},
                        subject="desk", at=now - 400))
    if load is not None:
        ledger.ingest(event("resource", "fixture-load", {"cpu_busy_pct": load}, subject="local-host",
                            at=now - measurement_age))


def settle(ledger, now):
    snapshot = ledger.snapshot("timer", now)
    decision = decision_for(snapshot, "script")
    candidate = ledger.propose(snapshot, decision, now)
    receipt = ledger.settle(candidate["id"], now)
    return {"condition": snapshot["condition"], "legal": snapshot["options"], "workspace": candidate["workspace"],
            "action": receipt["action"], "status": receipt["status"], "memory_refs": receipt["memory_refs"],
            "work_units": receipt["internal_units"]}


def replay(mode, load, *, measurement_age=0, count=1):
    ledger = Ledger(":memory:", attention=mode)
    with closing(ledger.db):
        seed(ledger, load, measurement_age=measurement_age)
        return [settle(ledger, NOW + n) for n in range(count)]


def experiment():
    return {
        "protocol": "workspace-interventions-v1",
        "low_load": replay("competition", 10)[0],
        "high_load": replay("competition", 90)[0],
        "same_high_load_with_broadcast_masked": replay("no-load", 90)[0],
        "same_low_load_with_journal_masked": replay("no-journal", 10)[0],
        "stale_load": replay("competition", 90, measurement_age=121)[0],
        "repeated_recall": replay("competition", None, count=3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(experiment(), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
