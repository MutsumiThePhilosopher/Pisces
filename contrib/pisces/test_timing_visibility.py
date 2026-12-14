"""Compare calendar silence with incomplete registration or health coverage."""
from contextlib import closing
import unittest

from cognition import decision_for
from ledger import Ledger
from timing_replay import NOW, LATE_HISTORY, event, seed


def registered(at, mode="coverage"):
    db = Ledger(":memory:", timing=mode)
    seed(db, LATE_HISTORY, due=NOW-120)
    db.ingest(event("expectation", "late-entry", dict(label="case", due=NOW), at=at, version=8))
    return db


class Visibility(unittest.TestCase):
    def test_registration_boundary(self):
        for mode, offset, expected in (("change-point", 1, "rest"), ("coverage", 0, "rest"),
                                       ("coverage", 1, "check")):
            with self.subTest(mode=mode, offset=offset):
                db = registered(NOW+offset, mode)
                with closing(db.db):
                    view = db.snapshot("timer", NOW+2)
                    choice = db.propose(view, decision_for(view, "script"), NOW+2)
                    receipt = db.settle(choice["id"], NOW+2)
                    self.assertEqual(receipt["status"], "applied")
                    self.assertEqual(receipt["action"], expected)
                    if expected == "check":
                        self.assertEqual(view["timing"]["reason"], "late_registration")
                        self.assertIsNone(view["timing"]["p_missing"])

    def test_past_blind_interval(self):
        db = registered(NOW+1)
        with closing(db.db):
            db.ingest(event("expectation", "next", dict(label="next", due=NOW+120), at=NOW+90, version=9))
            timing = db.snapshot("timer", NOW+120)["timing"]
            self.assertEqual(timing["censored"], 1)
            self.assertNotIn("late-entry", [s["event"] for s in timing["support"]])
            self.assertEqual(timing["state"], "observed_absence")

    def test_future_health_cannot_enable_check(self):
        db = registered(NOW-5)
        with closing(db.db):
            db.ingest(event("health", "down", dict(healthy=False), version=2, at=NOW))
            db.ingest(event("health", "back", dict(healthy=True), version=3, at=NOW+6))
            self.assertNotIn("check", db.snapshot("timer", NOW+2)["options"])
            self.assertEqual(db.next_deadline(NOW+2), NOW+6)
            view = db.snapshot("timer", NOW+6)
            self.assertIn("check", view["options"])
            self.assertIsNone(view["timing"]["p_missing"])
            choice = db.propose(view, decision_for(view, "script"), NOW+6)
            self.assertEqual(db.settle(choice["id"], NOW+4)["reason"], "not_yet_visible")
            self.assertFalse(db.status()["effects"])

    def test_future_grant_and_registration(self):
        db = registered(NOW+4)
        with closing(db.db):
            db.ingest(event("grant", "later", dict(action="check", allowed=True), version=2, at=NOW+8))
            for offset in (0, 4, 7):
                self.assertNotIn("check", db.snapshot("timer", NOW+offset)["options"])
            self.assertEqual(db.next_deadline(NOW+4), NOW+8)
            self.assertIn("check", db.snapshot("timer", NOW+8)["options"])

    def test_continue_waits_for_check_receipt(self):
        db = registered(NOW-5)
        with closing(db.db):
            db.ingest(event("grant", "next-step", dict(action="continue", allowed=True), at=NOW-5))
            view = db.snapshot("timer", NOW+45)
            check = db.propose(view, decision_for(view, "script"), NOW+45)
            self.assertEqual(db.settle(check["id"], NOW+45)["action"], "check")
            self.assertNotIn("continue", db.snapshot("timer", NOW+20)["options"])
            self.assertEqual(db.next_deadline(NOW+20), NOW+45)
            view = db.snapshot("timer", NOW+45)
            self.assertIn("continue", view["options"])
            step = db.propose(view, decision_for(view, "script"), NOW+45)
            self.assertEqual(db.settle(step["id"], NOW+20)["reason"], "not_yet_visible")
