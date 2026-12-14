"""Recover a single allocation slot after losing a worker response."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from calendar_isolation import seed_folder, worker
from independent import allocate
from ledger import Ledger
from prediction_replay import NOW


def replay(fault):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        left, right = root/"left", root/"right"
        seed_folder(left, "private-left", 6, True)
        seed_folder(right, "private-right", 5, True)
        trace = []
        for tick in (0, 0, -1, 1):
            now = NOW+tick
            own = Ledger(root/"personal.db")
            with closing(own.db), worker(left) as a, worker(right) as b:
                workers = [a, b]
                offers = {i: age for i, ask in enumerate(workers) if (age := ask("offer", now)) is not None}

                def check(slot):
                    if not trace and fault == "before":
                        raise ConnectionError("before dispatch")
                    applied = workers[slot]("check", now)
                    if not trace and fault == "after":
                        raise ConnectionError("response lost")
                    return applied

                try:
                    result = allocate(own, now, "shared", 2, offers, check)
                    action = result["action"]
                except ConnectionError:
                    action = "interrupted"
                except ValueError as error:
                    if str(error) != "allocation tick already consumed":
                        raise
                    action = "blocked"
                dump = "\n".join(own.db.iterdump())
                assert "private-left" not in dump and "private-right" not in dump
            counts = []
            for folder in (left, right):
                db = Ledger(folder/"calendar.db")
                with closing(db.db):
                    counts.append(len(db.status()["effects"]))
            trace.append(dict(tick=tick, action=action, effects=counts))
        return trace


def study():
    return {fault: replay(fault) for fault in ("none", "before", "after")}


class TickTests(unittest.TestCase):
    @needs_fixture("calendar-tick.json")
    def test_lost_response(self):
        rows = study()
        for fault, trace in rows.items():
            initial = [0, 0] if fault == "before" else [1, 0]
            self.assertEqual([r["effects"] for r in trace[:3]], [initial]*3)
            self.assertEqual([r["action"] for r in trace[1:]], ["blocked", "blocked", "check"])
            self.assertEqual(trace[-1]["effects"], [1, 0] if fault == "before" else [1, 1])
        self.assertEqual(rows, json.loads(Path(__file__).with_name("evidence").joinpath("calendar-tick.json").read_text()))

    def test_invalid_tick_and_nested_transaction(self):
        db = Ledger(":memory:")
        with closing(db.db):
            for tick in (True, 0, 2**63, float(NOW)):
                with self.assertRaisesRegex(ValueError, "invalid allocation tick"):
                    allocate(db, tick, "shared", 1, {0: 1}, self.fail)
            db.audit("uncommitted", at=NOW)
            with self.assertRaisesRegex(ValueError, "separate commit"):
                allocate(db, NOW, "shared", 1, {0: 1}, self.fail)
            db.db.rollback()
            self.assertFalse(db.db.execute("SELECT 1 FROM audit WHERE kind='uncommitted'").fetchone())
            self.assertEqual(allocate(db, NOW, "user-only", 0, {}, self.fail)["action"], "rest")

    def test_study_and_legacy_history(self):
        source = patch("independent.document_observations", return_value=[("reading", [(1, True, False)])])
        source.start()
        self.addCleanup(source.stop)
        db = Ledger(":memory:")
        with closing(db.db):
            with db.db:
                db.audit("allocation", at=NOW, action="check", slot=0, applied=True)
            with self.assertRaisesRegex(ValueError, "already consumed"):
                allocate(db, NOW, "shared", 0, {}, self.fail)
            self.assertEqual(allocate(db, NOW+1, "shared", 0, {}, self.fail)["action"], "study")
            with self.assertRaisesRegex(ValueError, "already consumed"):
                allocate(db, NOW+1, "user-only", 1, {0: 5}, self.fail)
            self.assertEqual(db.db.execute("SELECT count(*) FROM audit WHERE kind='document_study'").fetchone()[0], 1)


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
