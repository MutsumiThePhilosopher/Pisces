"""Cross-source attribution without changing the historical check result."""

from contextlib import closing
import json
import time
import unittest

from autobiography import episodes, recall, reconsider
from cognition import decision_for
from ledger import Ledger
from prediction_replay import NOW, event, seed
from test_replay import instance


def missed():
    db = Ledger(":memory:")
    seed(db, (), label="subject")
    view = db.snapshot("timer", NOW)
    proposal = db.propose(view, decision_for(view, "script"), NOW)
    receipt = db.settle(proposal["id"], NOW)
    assert receipt["observed"] == "confirmation_missing"
    return db


def propose(db, now):
    view = db.snapshot("timer", now)
    memory = recall(db, view, now)
    if memory:
        view["recollection"] = memory
    return db.propose(view, decision_for(view, "script"), now)


class MemoryTests(unittest.TestCase):
    def test_sources(self):
        report = {}
        for arm in ("all", "no_episode", "no_confirmation", "no_note", "different_person", "pending"):
            db = Ledger(":memory:") if arm == "no_episode" else missed()
            with closing(db.db):
                if arm == "no_episode":
                    seed(db, (), label="subject")
                if arm != "no_confirmation":
                    db.ingest(event("confirmation", "late", {"expected_version": 1}, at=NOW+1))
                if arm != "no_note":
                    who = "elsewhere" if arm == "different_person" else "calendar-source"
                    db.ingest(event("note", "journal", {"text": "not proof"}, subject=who, at=NOW+2))
                if arm == "pending":
                    db.ingest(event("expectation", "next", {"due": NOW+500, "label": "next"}, version=2, at=NOW+2))
                candidate = propose(db, NOW+3)
                receipt = db.settle(candidate["id"], NOW+3)
                report[arm] = [receipt["action"], "recollection" in candidate, receipt["memory_refs"]]
        self.assertEqual(report["all"], ["associate", True, ["journal"]])
        self.assertEqual(report["no_episode"], ["reflect", False, ["journal"]])
        self.assertEqual(report["no_confirmation"][:2], ["rest", False])
        self.assertEqual(report["no_note"], ["associate", True, []])
        self.assertEqual(report["different_person"], report["no_note"])
        self.assertEqual(report["pending"][:2], ["rest", False])
        print(json.dumps(report))

    def test_invalid_proof(self):
        db = missed()
        with closing(db.db):
            past = list(episodes(db))
            db.ingest(event("confirmation", "mismatch", {"expected_version": 2}, at=NOW+1))
            db.ingest(event("confirmation", "hidden", {"expected_version": 1}, at=NOW+1) | {"visible_to": ["other"]})
            db.ingest(event("confirmation", "future", {"expected_version": 1}, at=NOW+50))
            self.assertIsNone(reconsider(db, past, NOW+2))
            self.assertEqual(reconsider(db, past, NOW+50)["review"][1], "future")

    def test_note_revision_in_flight(self):
        db = missed()
        with closing(db.db):
            db.ingest(event("confirmation", "late", {"expected_version": 1}, at=NOW+1))
            db.ingest(event("note", "original", {"text": "original"}))
            first = propose(db, NOW+3)
            db.ingest(event("note", "corrected", {"text": "updated"}, version=2, at=NOW+4))
            self.assertEqual(db.settle(first["id"], NOW+5)["reason"], "changed_note")
            second = propose(db, NOW+6)
            self.assertEqual(db.settle(second["id"], NOW+6)["memory_refs"], ["corrected"])
            self.assertNotIn("recollection", propose(db, NOW+7))
            self.assertEqual(list(episodes(db))[0]["observed"], "confirmation_missing")

    def test_overlapping_reviews(self):
        db = missed()
        with closing(db.db):
            past = list(episodes(db))
            db.ingest(event("note", "context", {"text": "context"}))
            self.assertIsNone(reconsider(db, past, NOW+3))
            db.ingest(event("confirmation", "late", {"expected_version": 1}, at=NOW+1))
            self.assertIsNone(reconsider(db, [], NOW+3))
            self.assertEqual(reconsider(db, past, NOW+3)["review"][1:], ["late", "context"])
            first, second = propose(db, NOW+3), propose(db, NOW+3)
            self.assertEqual(db.settle(first["id"], NOW+4)["status"], "applied")
            self.assertEqual(db.settle(second["id"], NOW+4)["reason"], "already_reviewed")
            db.ingest(event("note", "revision", {"text": "new"}, version=2, at=NOW+5))
            self.assertEqual(propose(db, NOW+6)["recollection"]["review"][2], "revision")

    def test_restart(self):
        with instance("linked-recall") as run:
            run.start(replay=True)
            run.event("grant", "allowed", {"action": "check", "allowed": True})
            run.event("health", "online", {"healthy": True})
            run.event("expectation", "original", {"label": "test", "due": int(time.time())-1})
            first = run.candidate(action="check")
            run.ask("settle", candidate=first["id"])
            run.event("confirmation", "late", {"expected_version": 1})
            run.event("note", "record", {"text": "local"})
            run.kill()
            run.start(replay=True, autobiography=True)
            candidate = run.candidate(epoch=2, trigger="startup")
            self.assertEqual(candidate["recollection"]["review"], [first["id"], "late", "record"])
            self.assertEqual(run.receipt(candidate)["memory_refs"], ["record"])
            run.kill()
            run.start(replay=True, autobiography=True)
            self.assertNotIn("recollection", run.candidate(epoch=3, trigger="startup"))
            self.assertEqual(len(run.ask("status")["effects"]), 1)


if __name__ == "__main__":
    unittest.main()
