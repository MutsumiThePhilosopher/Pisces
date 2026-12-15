"""An asynchronous local receipt can change the winner within the same second."""
from contextlib import closing
import unittest
from unittest.mock import Mock, patch

from attention import decision_view
from cognition import decision_for
from idle_memory_replay import prepare
from ledger import Ledger
from prediction_replay import NOW, event
from runtime import Controller, Deliberation, RunOptions


class ReceiptAttention(unittest.TestCase):
    def trial(self, groups, interrupt="early"):
        controller = Controller.__new__(Controller)
        controller.options = RunOptions(model="script", replay=True, interrupt=interrupt, attention="idle-memory", idle_choice=True)
        controller.arm = Mock()
        controller.shadow = None
        db = controller.ledger = Ledger(":memory:", replay=True, attention="idle-memory")
        with closing(db.db), patch("time.time", return_value=NOW):
            db.idle_choice = True
            if groups:
                prepare(db, groups)
            else:
                db.ingest(event("note", "entry", dict(text="sample")))
            view = db.snapshot("timer", NOW)
            first = db.propose(view, decision_for(decision_view(view), "script"), NOW)
            controller.pending = Deliberation("pending", db.snapshot("timer", NOW))
            self.assertEqual(controller.settle(first["id"], NOW)["status"], "applied")
            active = controller.handle(dict(command="ticket_status", ticket="pending"))["active"]
            next_view = db.snapshot("timer", NOW)
            action = decision_for(decision_view(next_view), "script")["action"]
            return first["action"], active, action

    def test_same_action_new_episodes(self):
        self.assertEqual(self.trial(3), ("associate", False, "associate"))

    def test_study_finished(self):
        self.assertEqual(self.trial(1), ("explore", False, "associate"))

    def test_journal_cools(self):
        self.assertEqual(self.trial(0), ("reflect", False, "rest"))
        self.assertEqual(self.trial(0, "settlement"), ("reflect", True, "rest"))
