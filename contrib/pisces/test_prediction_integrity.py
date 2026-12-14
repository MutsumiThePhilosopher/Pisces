"""Confirm that incomplete evidence cannot support new shadow predictions."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest

from forecast_inquiry import advance, plan
from ledger import Ledger
from prediction_integrity_replay import study
from test_forecast_inquiry import append_checks


class IntegrityTests(unittest.TestCase):
    @needs_fixture("prediction-integrity-before.json", "prediction-integrity.json")
    def test_faults(self):
        root = Path(__file__).with_name("evidence")
        old = json.loads((root/"prediction-integrity-before.json").read_text())
        self.assertTrue(all(row["followup"] for row in old.values()))
        rows = study()
        self.assertEqual(rows, json.loads((root/"prediction-integrity.json").read_text()))
        self.assertEqual(set(old),set(rows))
        clean = rows.pop("clean")
        self.assertEqual(clean["surprises"],[5,6])
        self.assertEqual(clean["trial_brier"],old["clean"]["trial_brier"])
        self.assertAlmostEqual(clean["baseline_brier"],5/6)
        for row in rows.values():
            self.assertEqual(row,dict(state="unverified",trial_brier=None))

    def test_interrupted_learning(self):
        ledger = Ledger(":memory:")
        with closing(ledger.db):
            ledger.idle_choice = True
            append_checks(ledger,1,[1]*6)
            self.assertTrue(advance(ledger,int(time.time()),"open"))
            append_checks(ledger,7,[1])
            with ledger.db:
                ledger.db.execute("""DELETE FROM audit WHERE kind='prediction'
                    AND json_extract(body,'$.expectation')='source-expectation-7'""")
            append_checks(ledger,8,[1]*5)
            ids = ledger.db.execute("SELECT candidate FROM effects ORDER BY rowid DESC LIMIT 5")
            for key, in ids:
                self.assertNotIn("trial",ledger.candidate(key))
            result = plan(ledger,int(time.time()))
            self.assertEqual(result["state"],"unverified")
            self.assertNotIn("followup",result)
            self.assertEqual(ledger.db.execute("SELECT count(*) FROM effects").fetchone()[0],12)
