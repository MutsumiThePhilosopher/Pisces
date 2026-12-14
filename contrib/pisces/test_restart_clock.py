"""Reconcile evidence without performing work before its issue time."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

from continuity import resume
from file_replay import NOW, prepare
from file_workbench import FileGateway
from ledger import Ledger
from restart_clock_replay import study


class RestartTests(unittest.TestCase):
    @needs_fixture("restart-clock-before.json", "restart-clock.json")
    def test_crashes(self):
        root = Path(__file__).with_name("evidence")
        previous = json.loads((root/"restart-clock-before.json").read_text())
        self.assertEqual(previous["reversed"]["after"]["files"], 1)
        report = study()
        self.assertEqual(report, json.loads((root/"restart-clock.json").read_text()))
        for label, row in report.items():
            with self.subTest(label=label):
                self.assertEqual(row["gap"]["coverage"], "unknown")
                self.assertEqual(row["gap"]["last_record"], NOW)
                self.assertEqual(row["gap"]["clock_reversed"], label in ("reversed","witness"))
                self.assertEqual(row["interrupted"], 1 if label.endswith("_cut") else None)
                applied = int(label not in ("reversed","unverified"))
                for key in ("dispatch_attempts","files","receipts_consumed"):
                    self.assertEqual(row["after"][key], applied)
                self.assertEqual(row["after"]["unknown"], 1-applied)

    def test_before_issue_after_last_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder)
            path = state/"control.sqlite3"
            db = Ledger(path)
            with closing(db.db):
                resume(db, None, NOW-5)
                candidate = prepare(db)
                gateway = FileGateway.open(db,state,"keyed")
                def stop(point):
                    if point == "after-signout":
                        raise InterruptedError
                gateway.checkpoint = stop
                with self.assertRaises(InterruptedError):
                    db.settle(candidate["id"], NOW+10)
            db = Ledger(path)
            with closing(db.db):
                gateway = FileGateway.open(db,state)
                report = resume(db,gateway,NOW+5)
                self.assertFalse(report["gap"]["clock_reversed"])
                issue, = gateway.status()["signouts"]
                self.assertEqual(issue["reason"], "file_clock_reversed")
                self.assertEqual(issue["attempts"], 0)
                self.assertFalse(list((state/"file-effects").glob("*.json")))
