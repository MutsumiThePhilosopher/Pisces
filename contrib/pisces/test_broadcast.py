"""Check the actual thinker interface and revalidate the winner at settlement."""

from contextlib import closing
import json
from pathlib import Path
import tempfile
import time
import unittest

from attention import decision_view
from attention_replay import seed
from cognition import decision_for
from ledger import Ledger
from prediction_replay import event
from runtime import Controller, RunOptions


class BroadcastTests(unittest.TestCase):
    def controller(self, mode, interrupt="settlement"):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        controller = Controller(Path(root.name), RunOptions(model="script", attention=mode, interrupt=interrupt))
        self.addCleanup(controller.ledger.db.close)
        seed(controller.ledger, 10, now=int(time.time()))
        return controller

    def test_mask(self):
        report = {}
        for mode in ("competition", "no-journal", "no-load"):
            controller = self.controller(mode)
            packet = controller.handle(dict(command="snapshot", trigger="timer"))
            visible = packet["snapshot"]
            self.assertEqual(set(visible), {"workspace"})
            self.assertEqual(set(visible["workspace"]), {"broadcast"})
            self.assertNotIn("fixture-load", json.dumps(visible))
            self.assertNotIn("transit-note", json.dumps(visible))
            action = decision_for(visible, "script")
            ack = controller.handle(dict(command="propose", ticket=packet["ticket"], decision=action))
            self.assertEqual(set(ack), {"id", "action"})
            receipt = controller.ledger.receipt(ack["id"])
            report[mode] = dict(visible=visible, action=receipt["action"], refs=len(receipt["memory_refs"]))
        self.assertEqual(report["competition"]["refs"], 2)
        self.assertEqual(report["no-journal"]["refs"], 0)
        self.assertEqual(report["no-journal"]["action"], "rest")
        self.assertEqual(report["no-load"]["action"], "associate")
        print(json.dumps(report))

    def test_hidden_third(self):
        db = Ledger(":memory:", attention="competition")
        with closing(db.db):
            now = int(time.time())
            seed(db, 10, now=now)
            db.ingest(event("grant", "allow", dict(action="check", allowed=True), at=now))
            db.ingest(event("health", "live", dict(healthy=True), at=now))
            db.ingest(event("expectation", "case", dict(label="private", due=now), at=now))
            full = db.snapshot("timer", now)
            self.assertEqual(len(full["workspace"]["bids"]), 3)
            visible = decision_view(full)
            self.assertEqual(len(visible["workspace"]["broadcast"]), 2)
            self.assertNotIn("regulation", json.dumps(visible))
            self.assertNotIn("private", json.dumps(visible))
            candidate = db.propose(full, decision_for(visible, "script"), now)
            db.ingest(event("resource", "hot", dict(cpu_busy_pct=100), version=2, subject="local-host", at=now))
            self.assertEqual(db.settle(candidate["id"], now)["reason"], "superseded_broadcast")
            self.assertFalse(db.status()["effects"])

    def test_interrupt(self):
        controller = self.controller("competition", "early")
        first = controller.handle(dict(command="snapshot", trigger="timer"))
        for version, load in ((2, 11), (3, 95)):
            controller.handle(dict(command="event", event=event("resource", f"load-{version}", dict(cpu_busy_pct=load),
                                                               version=version, subject="local-host", at=int(time.time()))))
            active = controller.handle(dict(command="ticket_status", ticket=first["ticket"]))["active"]
            self.assertEqual(active, version == 2)
        result = controller.handle(dict(command="propose", ticket=first["ticket"],
                                        decision=decision_for(first["snapshot"], "script")))
        self.assertEqual(result, {"status": "cancelled"})
        self.assertFalse(controller.ledger.status()["candidates"])

    def test_same_action_changed_refs(self):
        controller = self.controller("competition")
        packet = controller.handle(dict(command="snapshot", trigger="timer"))
        controller.ledger.ingest(event("note", "replacement", dict(text="updated"), subject="desk",
                                       version=2, at=int(time.time())))
        result = controller.handle(dict(command="propose", ticket=packet["ticket"],
                                        decision=decision_for(packet["snapshot"], "script")))
        self.assertEqual(controller.ledger.receipt(result["id"])["reason"], "superseded_broadcast")


if __name__ == "__main__":
    unittest.main()
