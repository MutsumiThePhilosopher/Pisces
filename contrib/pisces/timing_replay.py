"""Replay visible arrivals, missing events and source outages on CPU."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from cognition import decision_for
from ledger import Ledger
from prediction_replay import NOW, event

LATE_HISTORY = (10, 10, 10, 10, 10, None)
MISSING_HISTORY = (None, None, None, None, None, 10)


def confirmation(ledger, version, at):
    ledger.ingest(event("confirmation", f"confirmation-{version}", {"expected_version": version},
                        version=version, at=at))


def seed(ledger, offsets, *, due=NOW, current_healthy=True, censor_first=False):
    ledger.ingest(event("grant", "check-grant", {"action": "check", "allowed": True}, at=due - 2000))
    ledger.ingest(event("health", "healthy-1", {"healthy": True}, at=due - 2000))
    health_version = 1
    for version, offset in enumerate(offsets, 1):
        past_due = due - 120 * (len(offsets) - version + 1)
        ledger.ingest(event("expectation", f"prior-{version}", {"label": "Expected answer", "due": past_due},
                            version=version, at=past_due - 30))
        if version == 1 and censor_first:
            ledger.ingest(event("health", "prior-outage", {"healthy": False}, version=2, at=past_due - 5))
            ledger.ingest(event("health", "prior-recovery", {"healthy": True}, version=3, at=past_due + 60))
            health_version = 3
        if offset is not None:
            confirmation(ledger, version, past_due + offset)
    version = len(offsets) + 1
    ledger.ingest(event("expectation", "current", {"label": "Expected answer", "due": due},
                        version=version, at=due - 30))
    if not current_healthy:
        ledger.ingest(event("health", "heldout-outage", {"healthy": False}, version=health_version + 1, at=due - 2))
    return version


def replay(mode, history, actual_arrival, *, current_healthy=True, censor_first=False):
    ledger = Ledger(":memory:", timing=mode)
    with closing(ledger.db):
        version = seed(ledger, history, current_healthy=current_healthy, censor_first=censor_first)
        rows = []
        delivered = False
        for offset in (0, 15, 45):
            now = NOW + offset
            if actual_arrival is not None and actual_arrival <= offset and not delivered:
                confirmation(ledger, version, NOW + actual_arrival)
                delivered = True
            snapshot = ledger.snapshot("timer", now)
            decision = decision_for(snapshot, "script")
            candidate = ledger.propose(snapshot, decision, now)
            receipt = ledger.settle(candidate["id"], now)
            timing = snapshot.get("timing")
            probability = timing.get("p_missing") if timing else None
            rows.append({"second": offset, "condition": snapshot["condition"], "legal": snapshot["options"],
                         "timing": timing, "action": receipt["action"], "status": receipt["status"],
                         "missing_brier": (probability - (actual_arrival is None)) ** 2 if probability is not None else None})
        checks = [row["second"] for row in rows if row["action"] == "check" and row["status"] == "applied"]
        return {"mode": mode, "actual_arrival": actual_arrival, "checks": checks, "frames": rows}


def experiment():
    variants = {
        "on_time": (LATE_HISTORY, 0, {}),
        "delayed": (LATE_HISTORY, 10, {}),
        "missing": (MISSING_HISTORY, None, {}),
        "rule_shift": (LATE_HISTORY, None, {}),
        "source_down": (MISSING_HISTORY, None, {"current_healthy": False}),
        "censored_history": (MISSING_HISTORY, None, {"censor_first": True}),
    }
    return {"protocol": "confirmation-time-v1", "cases": {
        name: {mode: replay(mode, history, arrival, **controls) for mode in ("fixed", "hazard")}
        for name, (history, arrival, controls) in variants.items()
    }}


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
