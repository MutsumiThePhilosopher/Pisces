"""Verify timing interventions, censoring, and native scheduling."""

from contextlib import closing
import time
import unittest

from ledger import Ledger
from test_replay import instance
from timing_replay import NOW, event, replay, seed

SHIFT = (10,)*4 + (None,)*4
MODE = "change-point"


class ChangeTests(unittest.TestCase):
    def test_matched_histograms(self):
        for mode, expected in (("hazard", ([15], [15])), (MODE, ([0], [15]))):
            pair = [replay(mode, history, None) for history in (SHIFT, SHIFT[::-1])]
            self.assertEqual(tuple(row["checks"] for row in pair), expected)
            self.assertEqual(pair[0]["frames"][0]["legal"], pair[1]["frames"][0]["legal"])
            self.assertTrue(all(r["frames"][-1]["timing"]["p_missing"] == 1 for r in pair))
        self.assertEqual(replay(MODE, SHIFT, 0)["checks"], [])
        self.assertEqual(replay(MODE, SHIFT[::-1], 10)["checks"], [])

    def test_censoring_and_recovery(self):
        row = replay(MODE, SHIFT, None, current_healthy=False)
        self.assertEqual(row["checks"], [])
        with closing((ledger := Ledger(":memory:", timing=MODE)).db):
            seed(ledger, SHIFT, current_healthy=False)
            ledger.ingest(event("health", "restored", {"healthy": True}, at=NOW+3, version=3))
            view = ledger.snapshot("timer", NOW+15)
            self.assertIsNone(view["timing"]["p_missing"])
            self.assertEqual(view["timing"]["state"], "unknown")
            self.assertIn("check", view["options"])
        for first in (None, 10):
            timing = replay(MODE, (first, *SHIFT[1:]), None, censor_first=True)["frames"][0]["timing"]
            self.assertEqual(timing["censored"], 1)
            self.assertEqual(len(timing["support"]), 7)
            self.assertNotIn("prior-1", [r["event"] for r in timing["support"]])

    def test_native_recheck(self):
        with instance("timing-shift") as run:
            run.state.mkdir(mode=0o700, exist_ok=True)
            ledger = Ledger(run.state / "control.sqlite3")
            with closing(ledger.db):
                seed(ledger, SHIFT[::-1], due=int(time.time())-9)
            run.start(timing=MODE)
            waiting = run.candidate(expectation="current", trigger="startup", action="rest")
            self.assertLess(waiting["timing"]["p_missing"], .2)
            checked = run.candidate(expectation="current", trigger="timer", action="check")
            self.assertGreater(checked["timing"]["p_missing"], .65)
            self.assertEqual(run.receipt(checked)["status"], "applied")


if __name__ == "__main__":
    unittest.main()
