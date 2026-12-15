"""A different subject may become actionable without changing the old grant."""
from contextlib import closing
import unittest
from unittest.mock import Mock, patch

from ledger import Ledger
from prediction_replay import NOW, event, seed
from priority_duplex import study
from runtime import Controller, Deliberation, RunOptions


class PriorityTests(unittest.TestCase):
    def test_last_prerequisite(self):
        for last in ("grant", "health", "expectation"):
            for age, expected in ((100, True), (1, False), (-60, False)):
                with self.subTest(last=last, age=age), patch("time.time", return_value=NOW):
                    controller = Controller.__new__(Controller)
                    controller.options = RunOptions(model="script", replay=True, interrupt="early")
                    controller.project = Mock()
                    db = controller.ledger = Ledger(":memory:", replay=True)
                    with closing(db.db):
                        seed(db, (), label="original")
                        fields = dict(grant=dict(action="check", allowed=True), health=dict(healthy=True),
                                      expectation=dict(label="other", due=NOW-age))
                        events = {k:event(k, "peer-"+k, v, subject="peer") for k, v in fields.items()}
                        for kind in events:
                            if kind != last:
                                db.ingest(events[kind])
                        view = db.snapshot("timer", NOW)
                        self.assertEqual(view["target"]["id"], "heldout")
                        controller.pending = Deliberation("prior", view)
                        command = dict(command="event", event=events[last])
                        controller.handle(command)
                        self.assertEqual(controller.pending.replaced_by, "peer-"+last if expected else None)
                        controller.pending = Deliberation("next", db.snapshot("timer", NOW))
                        self.assertEqual(controller.handle(command)["status"], "duplicate")
                        self.assertIsNone(controller.pending.replaced_by)

    def test_native(self):
        rows = study()
        for name, row in rows.items():
            self.assertTrue(row["before_exit"])
            self.assertEqual(row["first"], "peer" if name == "urgent" else "old")
            self.assertEqual(row["worker"], "cancelled" if name == "urgent" else "completed")
