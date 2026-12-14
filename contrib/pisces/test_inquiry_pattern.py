"""Unlabeled repeated histories, then independent prospective trials."""
from contextlib import closing
from pathlib import Path
import random
import tempfile
import time
import unittest

from forecast_inquiry import advance, history, plan
from ledger import Ledger
from test_forecast_inquiry import append_checks


class PatternStudy(unittest.TestCase):
    def test_discover_and_recheck(self):
        for length in (3, 4, 5, 7, 11):
            rng = random.Random(length)
            motif = [rng.randrange(2) for _ in range(length)]
            motif[:2] = [0, 1]
            while any(all(x == motif[i % p] for i, x in enumerate(motif))
                      for p in range(1, length) if length % p == 0):
                motif = [rng.randrange(2) for _ in range(length)]
            with self.subTest(length=length), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/"ledger"
                start = max(18, 3*length)
                outcomes = (motif * (start+20))
                db = Ledger(path)
                with closing(db.db):
                    db.idle_choice = True
                    append_checks(db, 1, outcomes[:start])
                    self.assertTrue(advance(db, int(time.time()), "open"))
                    task = history(db)[0]
                    self.assertEqual(task["method"], "cycle")
                    self.assertEqual(len(task["cycle"]), length)
                for i in (0, 6):
                    db = Ledger(path)
                    with closing(db.db):
                        db.idle_choice = True
                        pos = start+i
                        append_checks(db, pos+1, outcomes[pos:pos+6])
                        self.assertTrue(advance(db, int(time.time()), f"review-{i}"))
                        result = history(db)[0]
                        self.assertEqual(result["trial_errors"], 0)
                        self.assertEqual([db.candidate(k)["trial"]["found"] for k in result["refs"]],
                                         outcomes[pos:pos+6])
                        self.assertFalse(set(task["refs"]) & set(result["refs"]))
                        self.assertIsNone(plan(db, int(time.time())))

    def test_abandon_after_shift(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            append_checks(db, 1, [0,0,1,1]*6)
            self.assertTrue(advance(db, int(time.time()), "discover"))
            append_checks(db, 25, [1,1,0,0,1,1])
            self.assertTrue(advance(db, int(time.time()), "review"))
            result = history(db)[0]
            self.assertEqual(result["state"], "abandon")
            self.assertEqual(result["trial_errors"], 6)
            self.assertFalse(result.get("followup"))

    def test_frequent_wakes_revisit_an_incomplete_explanation(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            for version, outcome in enumerate([0, 1, 1]*12, 1):
                append_checks(db, version, [outcome])
                advance(db, int(time.time()), str(version))
            tasks = history(db)
            self.assertEqual(tasks[-1]["method"], "alternate")
            self.assertEqual(tasks[0]["method"], "cycle")
            self.assertEqual(tasks[0]["state"], "replicated")
            self.assertEqual(tasks[0]["trial_errors"], 0)

    def test_delayed_review_keeps_phase(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            values = [0, 0, 1, 1]*10
            append_checks(db, 1, values[:24])
            self.assertTrue(advance(db, int(time.time()), "discover"))
            append_checks(db, 25, values[24:33])
            self.assertTrue(advance(db, int(time.time()), "delayed"))
            self.assertEqual(history(db)[0]["skipped"], 3)
            append_checks(db, 34, values[33:39])
            self.assertTrue(advance(db, int(time.time()), "finish"))
            self.assertEqual(history(db)[0]["trial_errors"], 0)

    def test_noise_and_healthy_predictions(self):
        from forecast_inquiry import discover_cycle
        for seed in range(64):
            rng = random.Random(seed)
            rows = [(i, str(i), False, bool(rng.getrandbits(1))) for i in range(48)]
            self.assertIsNone(discover_cycle(rows))
        rows = [(i, str(i), bool(i%3), bool(i%3)) for i in range(30)]
        self.assertIsNone(discover_cycle(rows))
