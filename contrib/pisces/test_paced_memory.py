"""Check competition, effort masking, deadlines and persistent episode use."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from attention import decision_view
from cognition import decision_for
from ledger import Ledger
from prediction_replay import NOW, event
from paced_memory_replay import study
from test_forecast_inquiry import append_checks
from test_replay import instance


class PacedMemoryTests(unittest.TestCase):
    @needs_fixture("paced-memory.json")
    def test_controls(self):
        arms = study()
        expected = Path(__file__).with_name("evidence") / "paced-memory.json"
        self.assertEqual(arms, json.loads(expected.read_text()))
        rows = arms["combined"]["trace"]
        self.assertEqual([r["source"] for r in rows[:6]],
                         ["regulation", "regulation", "inquiry", "journal", "episode", "regulation"])
        self.assertEqual((len(rows[0]["bids"]), rows[0]["slots"]), (4, 2))
        self.assertEqual([r["notes"] for r in rows], [0, 0, 0, 2] + [0]*6)
        self.assertEqual(arms["combined"]["distinct"], 6)
        self.assertEqual(arms["no_memory"]["distinct"], 0)
        self.assertEqual(arms["no_notes"]["trace"][3]["source"], "episode")
        self.assertEqual(arms["unpaced"]["trace"][0]["source"], "inquiry")
        self.assertTrue(all(r["action"] == "rest" for r in arms["busy"]["trace"]))
        self.assertEqual([r["source"] for r in arms["masked"]["trace"][:5]],
                         ["inquiry", "journal", "episode", "episode", "episode"])
        self.assertEqual(arms["urgent"]["trace"][5]["action"], "check")
        for name, arm in arms.items():
            self.assertEqual(arm["effects"], 7 if name == "urgent" else 6)

    def test_interrupt_before_commit(self):
        db = Ledger(":memory:")
        with closing(db.db), patch("time.time", return_value=NOW):
            append_checks(db, 1, [1])
            db.attention, db.idle_choice = "paced-memory", True

            def propose():
                view = db.snapshot("timer", NOW)
                return db.propose(view, decision_for(decision_view(view), "script"), NOW)

            first = propose()
            self.assertIn("recollection", first)
            db.ingest(event("resource", "busy", dict(cpu_busy_pct=70), subject="local-host"))
            self.assertEqual(db.settle(first["id"], NOW)["reason"], "superseded_broadcast")
            db.ingest(event("resource", "free", dict(cpu_busy_pct=10), subject="local-host", version=2))
            retry = propose()
            self.assertEqual(first["recollection"]["refs"], retry["recollection"]["refs"])
            self.assertEqual(db.settle(retry["id"], NOW)["status"], "applied")

    def test_restart(self):
        with instance("paced-memory") as run:
            run.state.mkdir(mode=0o700, exist_ok=True)
            db = Ledger(run.state/"control.sqlite3")
            with closing(db.db), patch("time.time", return_value=int(time.time())-70):
                append_checks(db, 1, [1])
            for epoch, action in enumerate(("reflect", "rest"), 2):
                run.start(attention="paced-memory", idle_choice=True)
                choice = run.candidate(trigger="startup", epoch=epoch)
                self.assertEqual(choice["action"], action)
                self.assertEqual("recollection" in choice, epoch == 2)
                self.assertEqual(run.receipt(choice)["status"], "applied")
                self.assertEqual(len(run.ask("status")["effects"]), 1)
                if epoch == 2:
                    run.kill()
