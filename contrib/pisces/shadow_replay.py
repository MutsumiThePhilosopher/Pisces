"""Compare CPU shadow writes, frozen state, masked reads and exact notes."""

import argparse
from contextlib import closing
import json
from pathlib import Path

from ledger import Ledger
from prediction import CHECK_COST, FOUND, MISSED_FOUND_COST, MISSING
from prediction_replay import NOW, event
from shadow_memory import FORMAT, NORM_LIMIT, ShadowMemory, SubjectResidual

GROUPS = {"alder": "local", "birch": "local", "cypress": "local", "cedar": "remote", "hemlock": "remote"}
BASE = {"alder": True, "birch": True, "cedar": False, "hemlock": False}
DEMONSTRATIONS = 4
TARGETS = (("changed", "alder", False), ("unchanged-neighbor", "birch", True),
           ("unseen-neighbor", "cypress", True), ("unchanged-remote", "cedar", False),
           ("unchanged-remote", "hemlock", False))


def stage(ledger, subject, version, found, now):
    if version == 1:
        ledger.ingest(event("grant", f"allow-{subject}", {"action": "check", "allowed": True}, subject=subject, at=now))
        ledger.ingest(event("health", f"online-{subject}", {"healthy": True}, subject=subject, at=now))
    ledger.ingest(event("expectation", f"{subject}-{version}", {"due": now - 1, "label": "Synthetic confirmation"},
                        subject=subject, version=version, at=now))
    ledger.ingest(event("lookup", f"world-{subject}-{version}", {"expected_version": version, "found": found},
                        subject=subject, version=version, at=now))


def demonstrate(ledger, subject, versions, found, now):
    for offset, version in enumerate(versions):
        at = now + offset
        stage(ledger, subject, version, found, at)
        candidate = submit(ledger, "check", at)
        assert ledger.settle(candidate["id"], at)["observed"] == (FOUND if found else MISSING)
        yield candidate["id"]


def submit(ledger, action, now):
    snapshot = ledger.snapshot("timer", now)
    assert action in snapshot["options"]
    return ledger.propose(snapshot, {"action": action, "model": "script", "reason": "Isolated shadow fixture."}, now)


def choose(probability):
    return "check" if MISSED_FOUND_COST * probability >= CHECK_COST else "rest"


def assess(predict, targets=TARGETS):
    rows = []
    for kind, subject, found in targets:
        probability = predict(subject)
        action = choose(probability)
        # Each arm sees a separate workbench, with the same authorized view.
        ledger = Ledger(":memory:")
        with closing(ledger.db):
            stage(ledger, subject, 1, found, NOW)
            candidate = submit(ledger, action, NOW)
            receipt = ledger.settle(candidate["id"], NOW)
            effects = ledger.db.execute("SELECT count(*) FROM effects").fetchone()[0]
        rows.append({"class": kind, "subject": subject, "p_found": probability, "target_found": found,
                     "choice": action, "receipt": receipt["status"], "effects": effects,
                     "cost": CHECK_COST if action == "check" else MISSED_FOUND_COST * found,
                     "correct": action == ("check" if found else "rest")})
    return rows


def experiment():
    ledger = Ledger(":memory:")
    with closing(ledger.db):
        initial = ShadowMemory(GROUPS)
        for subject, found in BASE.items():
            for candidate in demonstrate(ledger, subject, range(1, DEMONSTRATIONS + 1), found, NOW - 100):
                assert initial.update(ledger, candidate)
        checkpoint = initial.checkpoint()
        frozen = ShadowMemory.restore(checkpoint, GROUPS)
        updated = ShadowMemory.restore(checkpoint, GROUPS)
        scoped = SubjectResidual(checkpoint, GROUPS)
        before_scoped = scoped.checkpoint()
        notes = dict(BASE)
        updates = 0
        for candidate in demonstrate(ledger, "alder", range(5, 5 + DEMONSTRATIONS), False, NOW - 10):
            updates += updated.update(ledger, candidate)
            assert not updated.update(ledger, candidate)
            assert scoped.update(ledger, candidate) and not scoped.update(ledger, candidate)
            notes["alder"] = False
        after = updated.checkpoint()
        rolled_back = ShadowMemory.restore(checkpoint, GROUPS)
        assert rolled_back.checkpoint() == frozen.checkpoint()
        restored_scoped = SubjectResidual.restore(scoped.checkpoint(), GROUPS)
        assert restored_scoped.base.checkpoint() == frozen.checkpoint()
    arms = {"frozen": assess(frozen.probability), "shadow_write": assess(updated.probability),
            "masked_read": assess(lambda _: 0.5),
            "scoped_notes": assess(lambda subject: float(notes[subject]) if subject in notes else 0.5),
            "rollback": assess(rolled_back.probability), "subject_residual": assess(restored_scoped.probability),
            "subject_residual_rollback": assess(SubjectResidual.restore(before_scoped, GROUPS).probability)}
    group_shift = (("unseen-group-shift", "cypress", False),)
    return {"format": FORMAT, "scope": "synthetic_calendar", "updates_after_fork": updates, "norm_limit": NORM_LIMIT,
            "initial_checkpoint": checkpoint, "updated_checkpoint": after, "arms": arms,
            "subject_residual_checkpoint": scoped.checkpoint(),
            "unseen_group_shift": {"subject_residual": assess(restored_scoped.probability, group_shift),
                                   "shared_write": assess(updated.probability, group_shift)},
            "correct_by_arm": {arm: sum(row["correct"] for row in rows) for arm, rows in arms.items()}}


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
