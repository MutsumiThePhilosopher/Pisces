"""Compare matched forecasts with and without older evidence."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest

from consolidation_replay import study
from ledger import Ledger
from prediction_replay import NOW, seed
from test_replay import instance


class ConsolidationTests(unittest.TestCase):
    @needs_fixture("consolidation.json")
    def test_matched(self):
        result = study()
        self.assertEqual(result, json.loads(Path(__file__).with_name("evidence").joinpath("consolidation.json").read_text()))
        cases = result["cases"]
        matched = ("frequent", "rare", "reversal", "corrected")
        self.assertEqual(len({cases[k]["frame"] for k in matched}), 1)
        # Boundary fixtures carry different expectation versions due to history length.
        self.assertEqual(len({cases[k]["frame"] for k in ("rare", "aged_out", "no_prior")}), 3)
        self.assertTrue(all(r["same_refs"] and r["status"]=="applied" for r in cases.values()))
        frequent, rare = cases["frequent"], cases["rare"]
        self.assertEqual(frequent["recent_p"], rare["recent_p"])
        self.assertEqual((frequent["action"], rare["action"]), ("check", "rest"))
        self.assertEqual(rare["recent_action"], "check")
        self.assertEqual(cases["reversal"], dict(rare, truth=True))
        self.assertEqual(cases["corrected"]["action"], "rest")
        self.assertEqual(cases["aged_out"]["summary"], dict(total=56, found=0, weight=1.5))
        self.assertEqual(cases["no_prior"]["p"], rare["recent_p"])
        sweep = result["sweep"]
        self.assertLess(sweep["stable"][1], sweep["stable"][0])
        self.assertGreater(sweep["reversal"][1], sweep["reversal"][0])

    def test_source(self):
        db = Ledger(":memory:", predictor="consolidated")
        with closing(db.db):
            seed(db, [True]*20, label="scope")
            self.assertIn("summary", db.snapshot("timer", NOW)["forecasts"]["check"])
            db.file_confirmations = object()
            blank = db.snapshot("timer", NOW)["forecasts"]["check"]
            self.assertNotIn("summary", blank)
            self.assertEqual(blank["feedback"], [])

    def test_native(self):
        with instance("summary-restart") as run:
            run.state.mkdir(mode=0o700, exist_ok=True)
            db = Ledger(run.state/"control.sqlite3")
            with closing(db.db):
                seed(db, [False]*12 + [False, False, False, True]*2, label="shared", now=int(time.time()))
            run.start(predictor="consolidated", policy="value")
            first = run.candidate(expectation="heldout", trigger="startup")
            self.assertEqual(first["action"], "rest")
            self.assertEqual(run.receipt(first)["status"], "applied")
            run.kill()
            run.start(predictor="experience", policy="value")
            second = run.candidate(expectation="heldout", trigger="startup", epoch=3)
            self.assertEqual(second["action"], "check")
            self.assertEqual(run.receipt(second)["status"], "applied")
