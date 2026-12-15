"""A real rest request is never converted to discretionary work."""
import unittest
from unittest.mock import patch

from cognition import decision_for
from idle_study import recent,study_once
from ledger import Ledger
from prediction_replay import NOW,event
from study_reserve import StudyLimits
from test_replay import instance


def prepare(db,action):
    snapshot = db.snapshot("timer",NOW)
    if action not in snapshot["options"]:
        raise AssertionError("unoffered action")
    return db.propose(snapshot,dict(action=action,model="script",reason="test"),NOW)["id"]


class QuietActivity(unittest.TestCase):
    def setUp(self):
        self.db = Ledger(":memory:")
        self.addCleanup(self.db.db.close)
        self.db.idle_study = True

    def test_rest_cannot_start_optional_work(self):
        key = prepare(self.db,"rest")
        with patch("idle_study.measure",side_effect=AssertionError):
            receipt = self.db.settle(key,NOW)
            self.assertEqual(receipt["internal_units"],0)
            self.assertIsNone(study_once(self.db,NOW,receipt))
        self.assertFalse(recent(self.db))

    def test_explicit_research_with_cost_and_idempotent_receipt(self):
        offered = self.db.snapshot("timer",NOW)
        self.assertEqual(decision_for(offered,"script")["action"],"research")
        request = prepare(self.db,"research")
        # A source-only checkout has no previous observations. Supply a
        # pair only to this isolated transaction; test actual settlement.
        pairs = [("comparison",[("a",True,False),("b",True,True)])]
        with patch("idle_study.observations",return_value=pairs):
            result = self.db.settle(request,NOW)
        self.assertEqual(result["action"],"research")
        self.assertEqual(result["internal_units"],1)
        self.assertEqual(result["status"],"applied")
        self.assertGreater(result["study_cpu_ns"],0)
        self.assertGreater(result["study_wall_ns"],0)
        self.assertGreaterEqual(result["study_reaped_ns"],0)
        with patch("idle_study.measure",side_effect=AssertionError):
            self.assertEqual(self.db.settle(request,NOW+1),result)
        self.assertEqual(recent(self.db)[0]["trigger"],request)

    def test_atomic_if_receipt_storage_fails(self):
        key = prepare(self.db,"research")
        with patch.object(self.db,"record_receipt",side_effect=OSError):
            with self.assertRaises(OSError):
                self.db.settle(key,NOW)
        self.assertFalse(recent(self.db))
        self.assertIsNone(self.db.receipt(key))

    def test_disabled_in_the_middle(self):
        key = prepare(self.db,"research")
        self.db.idle_study = False
        self.assertNotIn("research",self.db.snapshot("timer",NOW)["options"])
        self.assertEqual(self.db.settle(key,NOW)["status"],"rejected")
        self.assertFalse(recent(self.db))

    def test_accepted_task_preempts_research(self):
        key = prepare(self.db,"research")
        self.db.ingest(event("expectation","work",{"due":NOW+4,"label":"prior"}))
        self.assertEqual(self.db.settle(key,NOW)["reason"],"idle_interrupted")
        self.assertFalse(recent(self.db))

    def test_measured_loss_before_execution(self):
        limits = self.db.study_reserve = StudyLimits(".",1,None)
        with patch.object(limits.guards["study_reserve"],"measure",return_value=8*2**20):
            key = prepare(self.db,"research")
        with patch.object(limits.guards["study_reserve"],"measure",side_effect=OSError):
            result = self.db.settle(key,NOW)
        self.assertEqual(result["reason"],"study_paused")
        self.assertFalse(recent(self.db))

    def test_controller_honors_explicit_rest_with_research_enabled(self):
        with instance("explicit-rest") as run:
            run.start(idle_study=True)
            first = run.receipt(run.candidate(action="research"))
            self.assertEqual(first["status"],"applied")
            self.assertGreater(first["study_cpu_ns"],0)
            prior = run.ask("status")["studies"]
            if not prior:
                self.assertEqual(first["study_result"],"no_new_material")
            here = run.ask("snapshot",trigger="timer")
            self.assertIn("research",here["snapshot"]["options"])
            choice = run.ask("propose",ticket=here["ticket"],
                             decision=dict(action="rest",model="script",reason="rest"))
            self.assertEqual(run.receipt(choice)["internal_units"],0)
            self.assertEqual(run.ask("status")["studies"],prior)
            self.assertEqual(run.ask("stop")["status"],"stopping")
