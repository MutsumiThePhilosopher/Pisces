"""Keep historical checks readable without borrowing evidence across channels."""
from contextlib import closing
from pathlib import Path
import tempfile
import unittest

from autobiography import episodes, recall
from cognition import decision_for
from file_confirmation_replay import publish
from file_confirmations import FileConfirmations
from ledger import Ledger
from prediction_replay import NOW, SUBJECT, event, seed


class RecallScope(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "control.db"

    def test_pending_review(self):
        db = Ledger(self.path)
        with closing(db.db):
            seed(db, (), label="first")
            view = db.snapshot("timer", NOW)
            old = db.propose(view, decision_for(view, "script"), NOW)
            db.settle(old["id"], NOW)
            db.ingest(event("confirmation", "late", {"expected_version": 1}, at=NOW+1))
            view = db.snapshot("timer", NOW+2)
            view["recollection"] = recall(db, view, NOW+2)
            self.assertEqual(view["recollection"]["review"][:2], [old["id"], "late"])
            pending = db.propose(view, decision_for(view, "script"), NOW+2)
            db.file_confirmations = FileConfirmations.open(db, self.root, True)
            result = db.settle(pending["id"], NOW+3)
            self.assertEqual(result.get("reason"), "recollection_changed")
            self.assertIsNone(recall(db, db.snapshot("timer", NOW+3), NOW+3))
            self.assertEqual(list(episodes(db))[0]["id"], old["id"])

    def test_restart(self):
        db = Ledger(self.path)
        with closing(db.db):
            version = seed(db, [True], label="first")
            db.file_confirmations = FileConfirmations.open(db, self.root, True)
            view = db.snapshot("timer", NOW)
            current = db.propose(view, decision_for(view, "script"), NOW)
            publish(self.root, db.file_confirmations.directory, SUBJECT, "heldout", version)
            self.assertEqual(db.settle(current["id"], NOW)["status"], "applied")
        db = Ledger(self.path)
        with closing(db.db):
            db.file_confirmations = FileConfirmations.open(db, self.root, False)
            self.assertEqual(len(list(episodes(db))), 2)
            db.ingest(event("confirmation", "late", {"expected_version": version}, at=NOW+1))
            view = db.snapshot("timer", NOW+2)
            self.assertEqual(recall(db, view, NOW+2)["review"][:2], [current["id"], "late"])
            plain = recall(db, view, NOW)
            self.assertEqual(plain["refs"], [current["id"]])
            self.assertIsNone(plain["changed_outcome"])

    def test_rejected_file_read_stays_visible_without_an_observation(self):
        db = Ledger(self.path)
        with closing(db.db):
            seed(db, [True], label="first")
            db.file_confirmations = FileConfirmations.open(db, self.root, True)
            view = db.snapshot("timer", NOW)
            current = db.propose(view, decision_for(view, "script"), NOW)
            receipt = db.settle(current["id"], NOW)
            self.assertEqual(receipt["reason"], "file_confirmation_unverified")
            db.ingest(event("confirmation", "late", {"expected_version": 2}, at=NOW+1))
            memory = recall(db, db.snapshot("timer", NOW+1), NOW+1)
            self.assertEqual(memory["refs"], [current["id"]])
            self.assertEqual(memory["status"], "rejected")
            self.assertIsNone(memory["changed_outcome"])
