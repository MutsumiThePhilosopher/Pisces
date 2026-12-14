"""A bounded second block of predictions through the idle-choice path."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest

from forecast_inquiry import advance, plan
from inquiry_followup_replay import study
from ledger import Ledger
from test_forecast_inquiry import append_checks
from test_replay import instance


class FollowupTests(unittest.TestCase):
    @needs_fixture("inquiry-followup.json")
    def test_cases(self):
        rows = study()
        evidence = Path(__file__).with_name("evidence")/"inquiry-followup.json"
        self.assertEqual(rows, json.loads(evidence.read_text()))
        self.assertEqual(rows["abandon"], dict(first="abandon", followup=False))
        self.assertEqual(rows["stable"]["final"], "replicated")
        self.assertEqual(rows["reversal"]["final"], "abandon")
        self.assertEqual(rows["unresolved"]["final"], "inconclusive")
        self.assertEqual(rows["improved"]["final"], "promising")
        self.assertEqual(rows["missing"]["final"], "unverified")
        self.assertIsNone(rows["missing"]["brier"])
        self.assertEqual(rows["delayed"]["skipped"], 2)
        self.assertEqual(rows["delayed"]["probabilities"][0], .33333)
        for row in rows.values():
            self.assertFalse(row.get("continued"))

    def test_lost_anchor(self):
        db = Ledger(":memory:")
        with closing(db.db):
            db.idle_choice = True
            for start in (1,7):
                append_checks(db,start,[1]*6)
                self.assertTrue(advance(db, int(time.time()), str(start)))
            append_checks(db,13,[1]*128)
            result = plan(db, int(time.time()))
            self.assertEqual(result["state"], "lost_context")
            self.assertEqual(result["origin"], "7")

    def test_native_restart(self):
        with instance("prospective-repeat") as run:
            run.state.mkdir(mode=0o700, exist_ok=True)
            path = run.state/"control.sqlite3"
            previous = None
            for start, outcomes, expected in ((1,[1]*6,"waiting"), (7,[1]*6,"replicate"), (13,[0]*6,"abandon")):
                db = Ledger(path)
                with closing(db.db):
                    db.idle_choice = True
                    append_checks(db,start,outcomes)
                run.start(idle_choice=True)
                item = run.wait(lambda s: s["forecast_inquiries"][0]
                                if len(s["forecast_inquiries"]) == (start-1)//6+1 else None)
                self.assertEqual(item["state"], expected)
                if previous:
                    self.assertEqual(item["origin"], previous["trigger"])
                self.assertEqual(len(run.ask("status")["effects"]),start+5)
                previous = item
                if start < 13:
                    run.kill()
            self.assertNotIn("followup", previous)
