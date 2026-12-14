"""Replay accepted check-ins after the local clock moves backwards."""
from contextlib import closing
from pathlib import Path
import tempfile
import unittest

from concern import enable_reviews, from_ledger, review_once, review_plan
from ledger import Ledger
from test_follow_review import setup, post


class Rollback(unittest.TestCase):
    def test_delivery_stays_closed_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"ledger.db"
            db = Ledger(path)
            with closing(db.db):
                enable_reviews(db.db)
                setup(db, "cedar", 1000)
                post(db, "cedar", "receipt", "delivered", 1, 1010)
            db = Ledger(path)
            with closing(db.db):
                for mode in ("adaptive", "change-aware"):
                    view = from_ledger(db.db, 1005, mode)
                    self.assertIsNone(view["task"])
                    self.assertFalse(view["states"][0]["recall"])
                review_once(db, 1005, "startup")
                self.assertEqual(review_plan(db.db, 1005), (None, 1010))
                self.assertEqual(review_plan(db.db, 1010), (None, None))
                self.assertEqual(from_ledger(db.db, 1010)["states"][0]["status"], "already_contacted")
                self.assertFalse(db.db.execute("SELECT 1 FROM local_reviews").fetchone())

    def test_independent_topic_and_resumption(self):
        db = Ledger(":memory:")
        with closing(db.db):
            enable_reviews(db.db)
            setup(db, "cedar", 1000)
            setup(db, "cedar", 1000, topic="music")
            post(db, "cedar", "arrival", "arrival", 4, 1010)
            post(db, "cedar", "arrival", "arrival", 5, 1020)
            review_once(db, 1005, "timer")
            self.assertEqual(review_plan(db.db, 1005), (None, 1020))
            self.assertEqual(review_plan(db.db, 1020), (None, 1032))
            review_once(db, 1032, "timer")
            rows = db.db.execute("SELECT topic, anchor FROM local_reviews ORDER BY id")
            self.assertEqual(list(map(tuple, rows)), [("music", 990), ("garden", 1020)])

    def test_source_rearm_and_explicit_stop(self):
        db = Ledger(":memory:")
        with closing(db.db):
            enable_reviews(db.db)
            setup(db, "cedar", 1000)
            post(db, "cedar", "source", "online", 2, 1010)
            self.assertEqual(review_plan(db.db, 1005), (None, 1010))
            self.assertIsNotNone(review_plan(db.db, 1010)[0])
            post(db, "cedar", "scope", "revoked", 2, 1011)
            self.assertEqual(review_plan(db.db, 1005), (None, None))
            self.assertEqual(review_plan(db.db, 1011), (None, None))
