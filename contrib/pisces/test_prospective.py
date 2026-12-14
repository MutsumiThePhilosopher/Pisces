"""Require a prediction in the ledger before publishing each fixture outcome."""

from contextlib import closing
import json
from pathlib import Path
import tempfile
import time
import unittest

from file_confirmation_replay import SUBJECT, world_result
from file_confirmations import FileConfirmations
from forecast_inquiry import advance, history, plan
from ledger import Ledger
from prediction_replay import event
from test_forecast_inquiry import append_checks


class TrialTests(unittest.TestCase):
    def test_file_feedback(self):
        with tempfile.TemporaryDirectory() as root:
            state = Path(root)
            backing = state / "backing"
            backing.mkdir()
            trace = []
            for start in (1, 7, 10):
                ledger = Ledger(state / "control.sqlite3")
                with closing(ledger.db):
                    ledger.idle_choice = True
                    ledger.file_confirmations = FileConfirmations.open(ledger, state, True)
                    for version in range(start, {1:7, 7:10, 10:13}[start]):
                        now = int(time.time())
                        target = f"{SUBJECT}-{version}"
                        if version == 1:
                            ledger.ingest(event("grant", "authorized", dict(action="check", allowed=True), at=now))
                            ledger.ingest(event("health", "online", dict(healthy=True), at=now))
                        ledger.ingest(event("expectation", target, dict(label="fixture", due=now),
                                            version=version, at=now))
                        view = ledger.snapshot("timer", now)
                        self.assertIn("check", view["options"])
                        candidate = ledger.propose(view, dict(action="check", model="script", reason="test"), now)
                        trial = ledger.candidate(candidate["id"]).get("trial")
                        self.assertEqual(trial is not None, version > 6)
                        if trial:
                            self.assertEqual(trial["prior_trials"], version-7)
                            self.assertEqual(candidate["prediction"]["p_found"], 0)
                        found = version not in (10, 12)
                        proof = world_result(backing, state/"file-confirmations", version, found)
                        receipt = ledger.settle(candidate["id"], now)
                        self.assertEqual(receipt["evidence"], proof)
                        self.assertEqual(ledger.settle(candidate["id"], now), receipt)
                        if trial:
                            self.assertAlmostEqual(receipt["trial_brier"], (trial["p_found"]-found)**2)
                            trace.append(dict(check=version, actual=found, probability=trial["p_found"],
                                              loss=receipt["trial_brier"]))
                        if not found:
                            ledger.ingest(event("confirmation", f"later-{version}", dict(expected_version=version),
                                                version=version, at=now))
                    if start == 1:
                        self.assertTrue(advance(ledger, now, "open"))
                    if start == 7:
                        self.assertIsNone(plan(ledger, now))
                    if start == 10:
                        self.assertTrue(advance(ledger, now, "finish"))
                        final, original = history(ledger)
                        self.assertEqual(final["origin"], original["trigger"])
                        self.assertEqual(final["state"], "inconclusive")
                        self.assertAlmostEqual(final["trial_brier"], sum(r["loss"] for r in trace)/6)
                        self.assertEqual(final["scope"][2], "file_confirmation")
                        print(json.dumps(dict(trace=trace, **{k:final[k] for k in
                              ("question", "state", "trial_brier", "original_errors", "trial_errors")})))

    def test_missing_predictions(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            append_checks(db, 1, [1]*6)
            self.assertTrue(advance(db, int(time.time()), "open"))
            db.idle_choice = False
            append_checks(db, 7, [1]*6)
            db.idle_choice = True
            result = plan(db, int(time.time()))
            self.assertEqual(result["state"], "unverified")
            self.assertIsNone(result["trial_brier"])
            self.assertNotIn("trial_errors", result)

    def test_rejection_and_subject_boundary(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            append_checks(db, 1, [1]*6)
            now = int(time.time())
            self.assertTrue(advance(db, now, "open"))
            append_checks(db, 1, [1], subject="other")
            other = db.db.execute("SELECT candidate FROM effects WHERE subject='other'").fetchone()[0]
            self.assertNotIn("trial", db.candidate(other))
            db.ingest(event("expectation", "next", dict(label="test", due=now),
                            version=7, subject="source", at=now))
            def propose():
                return db.propose(db.snapshot("timer", now), dict(action="check", model="script",
                                                                  reason="test"), now)
            rejected = propose()
            self.assertEqual(db.settle(rejected["id"], now+120)["reason"], "expired")
            now += 121
            self.assertEqual(rejected["trial"], propose()["trial"])

    def test_alternate(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            append_checks(db, 1, [0,1]*3)
            self.assertTrue(advance(db, int(time.time()), "open"))
            append_checks(db, 7, [0,1]*3)
            result = plan(db, int(time.time()))
            self.assertEqual(result["state"], "replicate")
            self.assertIn("differ", result["question"])
            self.assertEqual(result["trial_errors"], 0)


if __name__ == "__main__":
    unittest.main()
