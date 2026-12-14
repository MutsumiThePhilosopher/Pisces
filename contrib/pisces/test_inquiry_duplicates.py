"""Receipt replay cannot move the discovery boundary or fill a trial window."""
from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import time
import unittest

from forecast_inquiry import advance, observations, plan
from inquiry_duplicates_replay import repeat, replay
from ledger import Ledger
from test_forecast_inquiry import append_checks


class DuplicateTests(unittest.TestCase):
    @needs_fixture("inquiry-duplicates-before.json", "inquiry-duplicates.json")
    def test_faults(self):
        folder = Path(__file__).with_name("evidence")
        old = json.loads((folder/"inquiry-duplicates-before.json").read_text())
        self.assertEqual(old["single"]["unique"], 1)
        self.assertEqual(old["single"]["decision"], "waiting")
        self.assertEqual(old["flood"]["decision"], "lost_context")
        result = replay()
        self.assertEqual(result, json.loads((folder/"inquiry-duplicates.json").read_text()))
        for name, row in result.items():
            self.assertEqual(row["effects"], old[name]["effects"])
            self.assertEqual(row["refs"], row["unique"])
            # A full block with duplicate audit evidence still fails chain verification.
            self.assertEqual(row["decision"], "unverified" if name == "complete" else None)

    def test_reopen_old_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.sqlite3"
            db = Ledger(path)
            with closing(db.db):
                db.idle_choice = True
                db.db.execute("DROP INDEX receipt_audit_candidate")
                append_checks(db, 1, [1]*6)
                self.assertTrue(advance(db, int(time.time()), "open"))
                append_checks(db, 7, [1]*5)
                before = observations(db, int(time.time()))
                repeat(db, 6, 150)
            db = Ledger(path)
            with closing(db.db):
                db.idle_choice = True
                self.assertEqual(before, observations(db, int(time.time())))
                self.assertIsNone(plan(db, int(time.time())))
                append_checks(db, 12, [1])
                result = plan(db, int(time.time()))
                self.assertEqual(result["state"], "replicate")
                self.assertEqual(len(set(result["refs"])), 6)
                self.assertEqual(db.db.execute(
                    "SELECT count(*) FROM audit WHERE kind='receipt'").fetchone()[0], 162)

    def test_new_observation_after_replayed_discovery(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            append_checks(db, 1, [1]*5)
            repeat(db, 2, 10)
            self.assertIsNone(plan(db, int(time.time())))
            append_checks(db, 6, [1])
            item = plan(db, int(time.time()))
            self.assertEqual(item["state"], "waiting")
            self.assertEqual([db.candidate(key)["expectation"] for key in item["refs"]],
                             [f"source-expectation-{i}" for i in range(1, 7)])
