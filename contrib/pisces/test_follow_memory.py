"""Test acquisition order separately from the event's reported time."""

from contextlib import closing
import json
import time
import unittest

from autobiography import follow_episodes
from concern import enable_reviews, review_once
from ledger import Ledger
from test_follow_review import post, setup
from test_memory_link import propose
from test_replay import instance

T = 1700000000


def prepare(db, now=T):
    db.follow_review = True
    enable_reviews(db.db)
    setup(db, "cedar", now-4)
    review_once(db, now, "timer")


def experiment():
    report = {}
    for delay in (None, -3, 0, 3):
        db = Ledger(":memory:")
        with closing(db.db):
            prepare(db)
            post(db, "cedar", "arrival", "arrival", 4, T-14)
            post(db, "peer", "arrival", "arrival", 1, T+1)
            post(db, "cedar", "arrival", "arrival", 1, T+1, "music")
            if delay is not None:
                post(db, "cedar", "arrival", "arrival", 5, T+delay)
                post(db, "cedar", "arrival", "arrival", 6, T+5)
            episode, = follow_episodes(db, T+6)
            candidate = propose(db, T+6)
            receipt = db.settle(candidate["id"], T+6)
            report[str(delay)] = dict(episode=episode, choice=receipt["action"], status=receipt["status"],
                                      next_choice=propose(db, T+7)["action"])
    return report


class FollowMemory(unittest.TestCase):
    def test_order(self):
        result = experiment()
        for key, ordering in zip(("None", "-3", "0", "3"), (None, "before_review", "same_second", "after_review")):
            row = result[key]
            self.assertEqual(row["episode"]["at_review"], "no_new_report")
            self.assertEqual(row["episode"]["ordering"], ordering)
            self.assertEqual(row["episode"]["report"], "cedar-garden-arrival-5" if ordering else None)
            self.assertEqual(row["choice"], "associate" if ordering else "rest")
            self.assertEqual((row["status"], row["next_choice"]), ("applied", "rest"))

    def test_scope_change(self):
        for kind, signal in (("scope","revoked"), ("scope","declined"), ("source","offline")):
            db = Ledger(":memory:")
            with closing(db.db):
                prepare(db)
                post(db, "cedar", "arrival", "arrival", 4, T+1)
                candidate = propose(db, T+1)
                self.assertEqual(candidate["action"], "associate")
                post(db, "cedar", kind, signal, 2, T+2)
                self.assertEqual(follow_episodes(db, T+2), [])
                self.assertEqual(db.settle(candidate["id"], T+2)["reason"], "follow_memory_changed")
                post(db, "cedar", kind, "online" if kind=="source" else "allowed", 3, T+3)
                self.assertEqual(propose(db, T+3)["action"], "associate" if kind=="source" else "rest")

    def test_native_recall(self):
        with instance("review-memory") as run:
            db = Ledger(run.state/"control.sqlite3")
            now = int(time.time())
            with closing(db.db):
                prepare(db, now-1)
                post(db, "cedar", "arrival", "arrival", 4, now)
            run.start(autobiography=True, follow_review=True)
            choice = run.candidate(trigger="startup", epoch=2)
            self.assertEqual(choice["action"], "associate")
            self.assertEqual(run.receipt(choice)["status"], "applied")
            episode, = run.ask("episodes")["follow_episodes"]
            self.assertEqual(episode, choice["recollection"]["follow"])
            run.kill()
            run.start(autobiography=True, follow_review=True)
            self.assertEqual(run.candidate(trigger="startup", epoch=3)["action"], "rest")
            self.assertEqual(run.ask("status")["effects"], [])


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
