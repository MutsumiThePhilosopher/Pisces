"""PS-25: no input arrives between the snapshot and the decision."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from attention_replay import seed
from cognition import decision_for
from prediction_replay import NOW, event
from runtime import Controller, RunOptions


class ClockTests(unittest.TestCase):
    def start(self, load=None, interrupt="early", attention="competition", appointment=True):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.c = Controller(Path(root.name), RunOptions(model="script", attention=attention, interrupt=interrupt))
        self.addCleanup(self.c.ledger.db.close)
        if load is not None:
            seed(self.c.ledger, load)
        if appointment:
            for kind, value in (("health", dict(healthy=True)), ("grant", dict(action="check", allowed=True)),
                                ("expectation", dict(label="meeting", due=NOW + 2))):
                self.c.ledger.ingest(event(kind, kind, value))
        self.snapshot(0)

    def call(self, seconds, command, **kwargs):
        with patch("runtime.time.time", return_value=NOW + seconds):
            return self.c.handle(dict(command=command, **kwargs))

    def snapshot(self, seconds):
        packet = self.call(seconds, "snapshot", trigger="timer")
        self.ticket = packet["ticket"]
        self.decision = decision_for(packet["snapshot"], "script")

    def active(self, seconds):
        return self.call(seconds, "ticket_status", ticket=self.ticket)["active"]

    def submit(self, seconds):
        return self.call(seconds, "propose", ticket=self.ticket, decision=self.decision)

    def test_due_poll_and_retry(self):
        self.start()
        self.assertEqual(self.decision["action"], "rest")
        self.assertTrue(self.active(1))
        self.assertFalse(self.call(2, "ticket_status", ticket="wrong")["active"])
        self.assertIsNone(self.c.pending.replaced_by)
        self.assertFalse(self.active(2))
        self.assertFalse(self.active(1))  # clock rollback cannot revive a cancelled ticket
        self.call(2, "cancelled", ticket=self.ticket)
        self.assertFalse(self.c.ledger.status()["effects"])
        self.snapshot(2)
        result = self.submit(2)
        self.assertEqual(result["action"], "check")
        self.assertEqual(self.c.ledger.receipt(result["id"])["status"], "applied")

    def test_submit_between_polls(self):
        self.start(95, appointment=False)
        self.assertTrue(self.active(120))
        self.assertEqual(self.submit(121), {"status": "cancelled"})
        self.snapshot(121)
        self.assertEqual(self.submit(121)["action"], "associate")

    def test_second_slot_change_then_overtake(self):
        self.start(60)
        self.assertTrue(self.active(2))
        self.assertTrue(self.active(21))
        self.assertFalse(self.active(22))

    def test_settlement_control(self):
        self.start(interrupt="settlement")
        self.assertTrue(self.active(2))
        receipt = self.c.ledger.receipt(self.submit(2)["id"])
        self.assertEqual(receipt["reason"], "superseded_broadcast")
        self.assertFalse(self.c.ledger.status()["effects"])

    def test_fixed_control(self):
        self.start(attention="fixed")
        self.assertTrue(self.active(2))
