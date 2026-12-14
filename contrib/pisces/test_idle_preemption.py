"""Interrupt a fixed-attention replay without spending the underlying memory."""
from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest
from unittest.mock import Mock

from cognition import decision_for
from idle_preemption import study, trial
from ledger import Ledger
from prediction_replay import event
from test_forecast_inquiry import append_checks


class PreemptionTests(unittest.TestCase):
    @needs_fixture("idle-preemption-before.json", "idle-preemption.json")
    def test_controller(self):
        root = Path(__file__).with_name("evidence")
        before = json.loads((root/"idle-preemption-before.json").read_text())
        results = study()
        self.assertEqual(results, json.loads((root/"idle-preemption.json").read_text()))
        for key, arms in results.items():
            action = {"1":"reflect", "2":"associate", "6":"explore"}[key]
            for change, row in arms.items():
                self.assertEqual(row["action"], action)
                self.assertEqual(row["effects"], int(key))
                if change in ("quiet", "light") or (change == "journal" and key == "6"):
                    self.assertEqual(row, before[key][change])
                    self.assertEqual(row["status"], "applied")
                else:
                    if key != "6":
                        self.assertEqual(before[key][change]["status"], "applied")
                    self.assertEqual(row["status"], "rejected")
                    self.assertEqual(row["next_action"], {"busy":"rest", "work":"check",
                                                          "journal":"reflect"}[change])

    def test_early(self):
        self.assertEqual(trial(2, "work", "early")["status"], "cancelled")

    def test_resume(self):
        for reason in ("reserve", "busy", "work", "duplicate"):
            with self.subTest(reason=reason):
                db = Ledger(":memory:")
                with closing(db.db):
                    db.idle_choice = True
                    append_checks(db, 1, [1,1])
                    now = int(time.time())
                    def propose():
                        view = db.snapshot("timer", now)
                        db.offer_idle(view, now, remember=True)
                        return db.propose(view, decision_for(view, "script"), now)
                    candidate = propose()
                    if reason == "reserve":
                        db.study_reserve = Mock()
                        db.study_reserve.poll.return_value = {"pause_study": True}
                        self.assertNotIn("recollection", propose())
                    elif reason == "busy":
                        db.ingest(event("resource", "hot", dict(cpu_busy_pct=95), subject="local-host", at=now))
                    elif reason == "work":
                        db.ingest(event("expectation", "job", dict(due=now,label="urgent"), at=now))
                    else:
                        self.assertEqual(db.settle(propose()["id"], now)["status"], "applied")
                    rejected = db.settle(candidate["id"], now)
                    self.assertEqual(rejected["status"], "rejected")
                    if reason == "reserve":
                        self.assertEqual(rejected["reason"], "study_paused")
                        db.study_reserve = None
                    if reason == "busy":
                        db.ingest(event("resource", "cool", dict(cpu_busy_pct=5), subject="local-host",
                                        version=2, at=now))
                    if reason == "work":
                        db.ingest(event("confirmation", "done", dict(expected_version=1), at=now))
                    retry = propose()
                    if reason == "duplicate":
                        self.assertEqual(retry["action"], "rest")
                    else:
                        self.assertEqual(retry["recollection"], candidate["recollection"])
                        self.assertEqual(db.settle(retry["id"], now)["status"], "applied")
                    self.assertEqual(db.settle(candidate["id"], now), rejected)
