"""Distinguish stopping obsolete work from changing the next actual proposal."""

from contextlib import closing
import json
import unittest
from unittest.mock import Mock

from ledger import Ledger
from prediction_replay import NOW, seed
from receipt_duplex import study
from runtime import Controller, Deliberation, RunOptions


class ReceiptTests(unittest.TestCase):
    def test_duplicates_do_not_rearm(self):
        controller = Controller.__new__(Controller)
        controller.options = RunOptions(model="script", replay=True, interrupt="early")
        controller.arm = Mock()
        controller.shadow = None
        db = controller.ledger = Ledger(":memory:", replay=True)
        with closing(db.db):
            seed(db, (), label="meeting")
            snapshot = db.snapshot("timer", NOW)
            first = db.propose(snapshot, dict(action="check", reason="pending", model="script"), NOW)
            controller.pending = Deliberation("pending", snapshot)
            receipt = controller.settle(first["id"], NOW)
            self.assertEqual(controller.pending.replaced_by, "receipt:"+first["id"])
            controller.pending = Deliberation("next", db.snapshot("timer", NOW+1))
            self.assertEqual(controller.settle(first["id"], NOW+1), receipt)
            self.assertIsNone(controller.pending.replaced_by)
            controller.arm.assert_called_once_with(NOW, soon=True)

    def test_native(self):
        data = study()
        print(json.dumps(data), flush=True)
        for arm, row in data.items():
            self.assertTrue(row["before_exit"])
            self.assertEqual(row["effects"].count(["old", "check"]), 1)
            if arm.endswith("other"):
                self.assertEqual((row["worker"], row["target"], row["status"]), ("completed", "urgent", "applied"))
            elif arm.startswith("settlement"):
                self.assertEqual((row["worker"], row["status"]), ("completed", "effect_already_applied"))
            else:
                self.assertEqual((row["worker"], row["status"]), ("cancelled", "applied"))
        self.assertEqual(data["early-found"]["next_action"], "rest")
        self.assertEqual(data["early-found"]["effects"], [["old", "check"]])
        self.assertEqual(data["early-missing"]["next_action"], "continue")
        self.assertEqual(data["early-missing"]["effects"], [["old", "check"], ["old", "continue"]])


if __name__ == "__main__":
    unittest.main()
