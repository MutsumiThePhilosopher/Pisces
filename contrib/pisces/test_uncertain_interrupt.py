"""Lose a local file dispatch reply while another ticket is active."""

from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from file_replay import counts, prepare
from file_workbench import FileGateway
from ledger import Ledger
from prediction_replay import NOW, event
from runtime import Controller, Deliberation, RunOptions


def trial(mode, written, unrelated):
    with tempfile.TemporaryDirectory() as root:
        state = Path(root)
        path = state/"control.sqlite3"
        controller = Controller.__new__(Controller)
        controller.options = RunOptions(model="script", replay=True, interrupt=mode)
        controller.arm = Mock()
        controller.project = Mock()
        controller.shadow = None
        db = controller.ledger = Ledger(path, replay=True)
        with closing(db.db):
            candidate = prepare(db)
            gate = controller.gateway = FileGateway.open(db, state, "query")
            if unrelated:
                for kind, key, value in (("grant", "other-check", {"action":"check", "allowed":True}),
                                         ("health", "online", {"healthy":True}),
                                         ("expectation", "urgent", {"due":NOW-50, "label":"urgent"})):
                    db.ingest(event(kind, key, value, subject="other"))
            snapshot = db.snapshot("timer", NOW)
            controller.pending = Deliberation("active", snapshot)
            execute = gate.world.execute

            def lost_reply(issue):
                if written:
                    execute(issue)
                raise OSError("injected lost reply")

            with patch.object(gate.world, "execute", lost_reply):
                outcome = controller.settle(candidate["id"], NOW)
            active = controller.handle(dict(command="ticket_status", ticket="active"))["active"]
            if not active:
                controller.handle(dict(command="cancelled", ticket="active"))
            before = counts(db.db, state)
            # No renewed authority to execute the old operation on restart.
            db.ingest(event("grant", "withdraw", {"action":"continue", "allowed":False}, version=2, at=NOW+1))
        db = Ledger(path, replay=True)
        with closing(db.db):
            gate = FileGateway.open(db, state)
            result, = gate.recover(NOW+2, retry=True)
            repeated = db.settle(candidate["id"], NOW+3)
            return dict(target=snapshot["target"]["id"], initial=outcome["status"], active=active,
                        wakes=controller.arm.call_count, before=before, recovered=result["status"],
                        repeated=repeated["status"], after=counts(db.db, state))


def study():
    return {f"{mode}-{phase}-{target}": trial(mode, phase=="after", target=="other")
            for mode in ("settlement", "early") for phase in ("before","after")
            for target in ("same","other")}


class UncertainTests(unittest.TestCase):
    def test_loss(self):
        rows = study()
        for label, row in rows.items():
            mode, phase, target = label.split("-")
            with self.subTest(label=label):
                cancel = mode == "early" and target == "same"
                self.assertEqual(row["target"], "urgent" if target=="other" else "friday")
                self.assertEqual(row["initial"], "unknown")
                self.assertEqual(row["active"], not cancel)
                self.assertEqual(row["wakes"], int(cancel))
                self.assertEqual(row["before"]["unknown"], 1)
                self.assertEqual(row["before"]["receipts_consumed"], 0)
                self.assertEqual(row["after"]["dispatch_attempts"], 1)
                self.assertEqual(row["after"]["files"], int(phase=="after"))
                self.assertEqual(row["after"]["receipts_consumed"], int(phase=="after"))
                self.assertEqual(row["recovered"], "applied" if phase=="after" else "unknown")
                self.assertEqual(row["repeated"], row["recovered"])


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
