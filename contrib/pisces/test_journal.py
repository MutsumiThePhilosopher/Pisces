from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import journal
from journal_replay import midway, replay
from ledger import Ledger
from prediction_replay import NOW, event


class JournalTests(unittest.TestCase):
    def test_pending(self):
        for value, ids in [({"text": "改到周五见"}, ["revision-2"]),
                           ({"text": "", "withdrawn": True}, [])]:
            self.assertEqual(midway(value), dict(current=ids, prior_status="rejected",
                                                 prior_reason="changed_note"))

    def test_other_subject(self):
        ledger = Ledger(":memory:")
        self.addCleanup(ledger.db.close)
        ledger.ingest(event("note", "one", {"text": "read"}))
        view = ledger.snapshot("inbox", NOW)
        candidate = ledger.propose(view, dict(action="reflect", reason="read", model="script"), NOW)
        ledger.ingest(event("note", "two", {"text": "other"}, subject="other"))
        self.assertEqual(ledger.settle(candidate["id"], NOW)["status"], "applied")

    def test_active_before_limit(self):
        ledger = Ledger(":memory:")
        self.addCleanup(ledger.db.close)
        for i in range(4):
            ledger.ingest(event("note", f"j-{i}", {"text": "new"}, subject=f"topic-{i}"))
        ledger.ingest(event("note", "retired", {"text": "", "withdrawn": True}, subject="topic-3", version=2))
        ledger.ingest(event("note", "future", {"text": "next"}, subject="future", at=NOW+3))
        self.assertEqual([n["id"] for n in ledger.snapshot("timer", NOW)["notes"]], ["j-2", "j-1", "j-0"])
        self.assertNotIn("text", journal.entry(ledger, "future", NOW))
        self.assertNotIn("text", journal.entry(ledger, "topic-3", NOW))
        self.assertEqual(journal.entry(ledger, "future", NOW+4)["text"], "next")
        late = event("note", "late", {"text": "old"}, subject="topic-3", version=1)
        self.assertEqual(ledger.ingest(late)["status"], "old_version")
        self.assertEqual(journal.entry(ledger, "topic-3", NOW)["status"], "withdrawn")

    @needs_fixture("journal.json")
    def test_cli(self):
        record = replay()
        self.assertEqual(record["versions"], [0, 1, 2, 3])
        self.assertEqual(record["stale"], "held")
        self.assertEqual(record["remaining"], ["周四见"])
        self.assertTrue(record["used_corrected"])
        self.assertFalse(record["used_original"] or record["text_after"] or record["journal_text_projected"])
        self.assertEqual(record["withdrawn"], "withdrawn")
        self.assertEqual(record["recalled"], "改到周五见")
        self.assertEqual(record, json.loads((Path(__file__).parent/"evidence/journal.json").read_text())["cli"])
