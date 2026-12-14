"""Test prediction under missing feedback and real Headlong restarts."""

from contextlib import closing
import time
import unittest

from drift_replay import replay
from ledger import Ledger
from prediction import drift
from prediction_replay import NOW, SUBJECT, event, seed
from test_replay import instance


class DriftTests(unittest.TestCase):
    def test_unseen_reversals_do_not_leak(self):
        absent = replay([False]*24, "drift")
        for start in range(4, 17):
            changed = replay([False]*start + [True]*(24-start), "drift")
            probe = next(i for i in range(start, 24) if changed[i]["check"])
            self.assertLessEqual(probe-start, 4)
            for i in range(start, probe+1):
                self.assertEqual(changed[i]["p"], absent[i]["p"])
                self.assertEqual(changed[i]["check"], absent[i]["check"])
            self.assertAlmostEqual(changed[probe]["error"], 1-changed[probe]["p"], places=4)
            self.assertTrue(changed[probe+1]["check"])
            self.assertFalse(absent[probe+1]["check"])
        self.assertFalse(any(r["check"] for r in replay([False]*4+[True]*20, "static")[3:]))

    def test_feedback_channel_and_clock(self):
        ledger = Ledger(":memory:", predictor="drift", policy="value")
        with closing(ledger.db):
            seed(ledger, [False]*3, label="fixture")
            original = ledger.snapshot("timer", NOW)["forecasts"]["check"]
            ledger.ingest(event("expectation", "obsolete", dict(label="stale", due=NOW), version=1))
            self.assertEqual(original, ledger.snapshot("timer", NOW+500)["forecasts"]["check"])
            ledger.file_confirmations = object()
            history = ledger.drift_history(SUBJECT, "heldout", NOW)
            self.assertEqual(history, [(None, None)]*3)
            self.assertEqual(drift(history)["p_found"], .5)

    def test_restart_and_recheck(self):
        now = int(time.time())
        with instance("drift-restart") as run:
            run.state.mkdir(mode=0o700, exist_ok=True)
            path = run.state / "control.sqlite3"
            ledger = Ledger(path)
            with closing(ledger.db):
                seed(ledger, [False]*3, label="fixture", now=now)
            run.start(predictor="drift", policy="value")
            first = run.candidate(expectation="heldout", trigger="startup", action="rest")
            self.assertEqual(run.receipt(first)["status"], "applied")
            run.kill()
            ledger = Ledger(path)
            with closing(ledger.db):
                for version in range(5, 9):
                    ledger.ingest(event("expectation", f"due-{version}", dict(label="fixture", due=now-1),
                                        version=version, at=now))
            run.start(predictor="drift", policy="value")
            probe = run.candidate(expectation="due-8", trigger="startup", action="check")
            self.assertEqual(probe["prediction"]["skipped"], 4)
            self.assertEqual(len(probe["prediction"]["feedback"]), 3)
            self.assertLess(run.receipt(probe)["prediction_error"], 0)
