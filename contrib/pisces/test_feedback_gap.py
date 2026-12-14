"""An unavailable check cannot be silently replaced by a later success."""
from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest

from feedback_gap_replay import study
from forecast_inquiry import advance, history, offer, plan, predict_trial
from ledger import Ledger
from test_forecast_inquiry import append_checks


class FeedbackGapTests(unittest.TestCase):
    @needs_fixture("feedback-gap-before.json", "feedback-gap.json")
    def test_cases(self):
        root = Path(__file__).with_name("evidence")
        before = json.loads((root/"feedback-gap-before.json").read_text())
        current = study()
        self.assertEqual(current, json.loads((root/"feedback-gap.json").read_text()))
        for name, row in current.items():
            if name in ("clean", "unrelated"):
                self.assertEqual(row, before[name])
                self.assertTrue(row["scored"])
            else:
                self.assertTrue(before[name]["scored"])
                self.assertEqual(row, dict(effects=before[name]["effects"], state="unverified",
                                           predictions=0, followup=False, scored=False))

    def test_future_then_visible(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            append_checks(db, 1, [1]*6)
            now = int(time.time())
            selected = plan(db, now)
            self.assertNotIn("effect_boundary", offer(selected))
            self.assertTrue(advance(db, now, "open"))
            append_checks(db, 7, [0])
            key, raw = db.db.execute("SELECT id,body FROM receipts ORDER BY rowid DESC LIMIT 1").fetchone()
            candidate = db.candidate(key)
            with db.db:
                db.db.execute("UPDATE receipts SET body=json_set(body,'$.at',?) WHERE id=?", (now+20,key))
                db.db.execute("""UPDATE audit SET body=(SELECT body FROM receipts WHERE id=?)
                                 WHERE kind='receipt' AND json_extract(body,'$.candidate')=?""", (key,key))
            self.assertIsNone(predict_trial(db, candidate, now))
            result = predict_trial(db, candidate, now+20)
            self.assertEqual(result["support"], key)
            self.assertEqual(result["prior_trials"], 1)
            self.assertFalse(result["found"])
            self.assertEqual(len(history(db)), 1)
