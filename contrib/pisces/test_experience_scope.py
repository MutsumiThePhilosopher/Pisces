"""Switch evidence sources on the same ledger without carrying simulated outcomes."""
from contextlib import closing
from pathlib import Path
import tempfile
import unittest

from cognition import decision_for
from file_confirmation_replay import publish
from file_confirmations import FileConfirmations
from ledger import Ledger
from prediction_replay import NOW, SUBJECT, event, seed


class ExperienceScope(unittest.TestCase):
    def test_switch_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"control.db"
            db = Ledger(path, predictor="experience", policy="value")
            with closing(db.db):
                version = seed(db, [False]*8, label="old")
                old = db.snapshot("timer", NOW)
                self.assertEqual(decision_for(old, "script")["action"], "rest")
                db.file_confirmations = FileConfirmations.open(db, root, True)
                view = db.snapshot("timer", NOW)
                self.assertEqual(view["forecasts"]["check"]["feedback"], [])
                decision = decision_for(view, "script")
                self.assertEqual(decision["action"], "check")
                candidate = db.propose(view, decision, NOW)
                proof = publish(root, db.file_confirmations.directory, SUBJECT, "heldout", version)
                self.assertEqual(db.settle(candidate["id"], NOW)["evidence"], proof)
            db = Ledger(path, predictor="experience", policy="value")
            with closing(db.db):
                db.file_confirmations = FileConfirmations.open(db, root, False)
                db.ingest(event("expectation", "next", dict(label="next", due=NOW+1),
                                at=NOW+1, version=version+1))
                feedback = db.snapshot("timer", NOW+1)["forecasts"]["check"]["feedback"]
                self.assertEqual(feedback, [candidate["id"]])
                self.assertEqual(len(db.status()["effects"]), 9)

    def test_rollback(self):
        db = Ledger(":memory:", predictor="experience", policy="value")
        with closing(db.db):
            seed(db, [False]*4, label="old")
            db.ingest(event("expectation", "replacement", dict(label="changed", due=NOW-30),
                            at=NOW-30, version=6))
            early = db.snapshot("timer", NOW-21)["forecasts"]["check"]
            full = db.snapshot("timer", NOW)["forecasts"]["check"]
            self.assertEqual(len(full["feedback"]), 4)
            self.assertEqual(early["feedback"], full["feedback"][2:])
