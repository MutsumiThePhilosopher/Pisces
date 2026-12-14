"""Compare internal bids and actual receipts on quiet Headlong starts."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import time
import unittest

from attention import decision_view
from cognition import decision_for
from idle_memory_replay import prepare, study
from ledger import Ledger
from test_replay import instance


class IdleMemoryTests(unittest.TestCase):
    @needs_fixture("idle-memory.json")
    def test_sequences(self):
        rows = study()
        expected = Path(__file__).with_name("evidence")/"idle-memory.json"
        self.assertEqual(rows, json.loads(expected.read_text()))
        for key, arms in rows.items():
            ranked = arms["ranked"]
            self.assertEqual(ranked["distinct_episodes"], 6)
            self.assertEqual(ranked["trace"][-1]["action"], "rest")
            self.assertTrue(all(r["effects"] == 6 for r in arms.values()))
            self.assertEqual(arms["control"]["distinct_episodes"], 0)
            self.assertFalse(any(r["units"] for r in arms["load"]["trace"]))
            self.assertEqual(ranked["trace"][0]["action"],
                             {"1":"explore","3":"associate","6":"reflect"}[key])

    def test_superseded(self):
        db = Ledger(":memory:", attention="idle-memory")
        with closing(db.db):
            db.idle_choice = True
            prepare(db,3)
            now = int(time.time())
            view = db.snapshot("timer",now)
            public = decision_view(view)
            self.assertNotIn("recollection", public)
            self.assertNotIn("refs", public["workspace"]["broadcast"][0])
            decision = decision_for(public,"script")
            first, second = [db.propose(view, decision, now) for _ in range(2)]
            self.assertEqual(db.settle(first["id"],now)["status"],"applied")
            self.assertEqual(db.settle(second["id"],now)["reason"],"superseded_broadcast")
            self.assertNotIn("recollection",db.snapshot("inbox",now))

    def test_restart(self):
        with instance("idle-memory") as run:
            run.state.mkdir(mode=0o700, exist_ok=True)
            ledger = Ledger(run.state/"control.sqlite3")
            with closing(ledger.db):
                prepare(ledger,1)
            seen = set()
            for epoch, action in enumerate(("explore","associate","associate"),2):
                run.start(idle_choice=True, attention="idle-memory")
                candidate = run.candidate(trigger="startup",epoch=epoch)
                self.assertEqual(candidate["action"],action)
                self.assertEqual(run.receipt(candidate)["status"],"applied")
                if action == "explore":
                    self.assertNotIn("recollection",candidate)
                else:
                    refs = candidate["recollection"]["refs"]
                    self.assertEqual(len(refs),2)
                    self.assertFalse(seen.intersection(refs))
                    seen.update(refs)
                self.assertEqual(len(run.ask("status")["effects"]),6)
                if epoch < 4:
                    run.kill()
