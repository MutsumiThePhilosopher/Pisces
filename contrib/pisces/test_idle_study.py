"""Exercise idle admission, finite review and evidence changes without a network."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import tempfile
import unittest

from idle_study import extensions, plan, recent, study_once
from idle_extension_replay import replay
from ledger import Ledger
from prediction_replay import NOW, event


class IdleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ledger = Ledger(Path(temp.name) / "state.sqlite3")
        self.addCleanup(self.ledger.db.close)

    def wake(self, token):
        study_once(self.ledger, NOW, dict(action="research", status="proposed", candidate=token))

    def test_busy_and_pending(self):
        self.ledger.ingest(event("resource", "busy", {"cpu_busy_pct": 92}, subject="local-host"))
        self.wake("busy")
        self.assertFalse(recent(self.ledger))
        self.ledger.ingest(event("resource", "idle", {"cpu_busy_pct": 6}, subject="local-host", version=2))
        self.ledger.ingest(event("expectation", "pending", {"due": NOW + 5, "label": "work"}))
        self.wake("pending")
        self.assertFalse(recent(self.ledger))

    def test_revision(self):
        pairs = [(1, False, True), (2, False, True)]
        seen = {plan([("reading", pairs)], set())["digest"]}
        self.assertIsNone(plan([("reading", pairs[::-1])], seen))
        self.assertIsNotNone(plan([("reading", pairs + [(3, True, False)])], seen))

    @needs_fixture("idle-extension.json")
    def test_bounded_reopen(self):
        expected = json.loads(Path(__file__).with_name("evidence").joinpath("idle-extension.json").read_text())
        self.assertEqual(replay(), expected)

    @needs_fixture("attention-transfer.json", "document-exploration.json", "ps15-sweep.json")
    def test_busy_pauses_existing_extension(self):
        for i in range(14):
            self.wake(str(i))
        self.assertEqual(len(extensions(self.ledger)), 1)
        self.ledger.ingest(event("resource", "busy", {"cpu_busy_pct": 95}, subject="local-host"))
        self.wake("blocked")
        self.assertEqual(len(extensions(self.ledger)), 1)
        self.ledger.ingest(event("resource", "idle", {"cpu_busy_pct": 5}, subject="local-host", version=2))
        self.wake("resumed")
        self.wake("resumed")
        self.assertEqual(len(extensions(self.ledger)), 2)

    @needs_fixture("attention-transfer.json", "document-exploration.json", "ps15-sweep.json")
    def test_saturates(self):
        self.wake("first")
        self.wake("first")
        self.assertEqual(len(recent(self.ledger)), 1)
        for i in range(18):
            self.wake(str(i))
        result = recent(self.ledger)
        self.assertEqual(len(result), 13)
        self.assertEqual(len({row["digest"] for row in result}), 13)
        self.assertIn("unresolved", {row["finding"] for row in result})
        self.assertEqual(result[-1]["replication"]["baseline_hits"], 112)


if __name__ == "__main__":
    unittest.main()
