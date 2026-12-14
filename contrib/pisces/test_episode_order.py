"""Separate event time from first learning about a confirmation."""
from contextlib import closing
import unittest

from autobiography import episodes, reconsider
from prediction_replay import NOW, event
from test_memory_link import missed, propose


class EpisodeOrder(unittest.TestCase):
    def test_report_order(self):
        for offset, ordering in ((-1, "before_check"), (0, "same_second"), (1, "after_check")):
            with self.subTest(offset=offset):
                db = missed()
                with closing(db.db):
                    original = list(episodes(db))
                    db.ingest(event("confirmation", "report", dict(expected_version=1), at=NOW+offset))
                    candidate = propose(db, NOW+2)
                    self.assertIn("received later", candidate["decision"]["reason"])
                    memory = candidate["recollection"]
                    self.assertEqual(memory["report_time"], ordering)
                    self.assertEqual(memory["review"][1], "report")
                    self.assertEqual(memory["observed_at_check"], "confirmation_missing")
                    self.assertEqual(memory["hypothetical_rest"], "unchanged")
                    self.assertIsNone(memory["changed_outcome"])
                    self.assertEqual(db.settle(candidate["id"], NOW+3)["status"], "applied")
                    self.assertEqual(list(episodes(db)), original)
                    self.assertIsNone(reconsider(db, original, NOW+4))

    def test_unproven_order(self):
        for kind in ("receipt", "event"):
            with self.subTest(kind=kind):
                db = missed()
                with closing(db.db):
                    db.ingest(event("confirmation", "report", dict(expected_version=1), at=NOW+1))
                    # Simulate an incomplete audit, preserving both source tables.
                    db.db.execute("DELETE FROM audit WHERE kind=?", (kind,))
                    self.assertIsNone(reconsider(db, list(episodes(db)), NOW+2))

    def test_reversed_audit_order(self):
        db = missed()
        with closing(db.db):
            db.ingest(event("confirmation", "report", dict(expected_version=1), at=NOW+1))
            db.db.execute("UPDATE audit SET seq=(SELECT max(seq)+1 FROM audit) WHERE kind='receipt'")
            self.assertIsNone(reconsider(db, list(episodes(db)), NOW+2))

    def test_rollback_at_settlement(self):
        db = missed()
        with closing(db.db):
            db.ingest(event("confirmation", "report", dict(expected_version=1), at=NOW+5))
            first = propose(db, NOW+6)
            self.assertEqual(db.settle(first["id"], NOW+4)["reason"], "review_not_visible")
            self.assertFalse(db.recent_reviews())
            again = propose(db, NOW+7)
            self.assertEqual(db.settle(again["id"], NOW+7)["status"], "applied")
