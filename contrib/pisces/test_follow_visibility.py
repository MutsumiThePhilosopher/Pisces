"""Exercise competition for local recall across topic boundaries and restarts."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

from autobiography import follow_episodes
from concern import enable_reviews, review_once
from ledger import Ledger
from test_follow_review import setup, post
from test_memory_link import propose


def trial(count, signal):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"state.db"
        db = Ledger(path)
        with closing(db.db):
            enable_reviews(db.db)
            for i in range(count+1):
                topic = f"topic-{i:02}"
                setup(db, "cedar", 1000, topic=topic)
                review_once(db, 1002, "timer")
                post(db, "cedar", "arrival", "arrival", 4, 1003, topic)
                if i and signal:
                    kind = "source" if signal == "offline" else "scope"
                    post(db, "cedar", kind, signal, 2, 1004, topic)
                    if kind == "scope":
                        post(db, "cedar", kind, "allowed", 3, 1005, topic)
        db = Ledger(path)
        with closing(db.db):
            db.follow_review = True
            topics = [row["topic"] for row in follow_episodes(db, 1006)]
            first = propose(db, 1006)
            receipt = db.settle(first["id"], 1006)
            if signal == "offline":
                post(db, "cedar", "source", "online", 3, 1007, "topic-01")
        db = Ledger(path)
        with closing(db.db):
            db.follow_review = True
            second = propose(db, 1008)
            return dict(visible=topics, first=first["action"], status=receipt["status"],
                        next_topic=second.get("recollection", {}).get("follow", {}).get("topic"),
                        effects=len(db.status()["effects"]))


def replay():
    return {str(signal): trial(32, signal) for signal in ("revoked", "declined", "offline", None)}


class VisibilityTests(unittest.TestCase):
    def test_scope_is_a_pair(self):
        db = Ledger(":memory:")
        with closing(db.db):
            enable_reviews(db.db)
            db.follow_review = True
            for actor in ("cedar", "linden"):
                for topic in ("garden", "music"):
                    setup(db, actor, 1000, topic=topic)
                    review_once(db, 1002, "timer")
                    post(db, actor, "arrival", "arrival", 4, 1003, topic)
            post(db, "cedar", "scope", "declined", 2, 1004, "garden")
            post(db, "linden", "scope", "revoked", 2, 1004, "music")
            rows = follow_episodes(db, 1005)
            self.assertEqual([(r["subject"], r["topic"]) for r in rows],
                             [("linden", "garden"), ("cedar", "music")])

    @needs_fixture("follow-visible.json")
    def test_overflow(self):
        rows = replay()
        for name, row in rows.items():
            self.assertEqual(row["effects"], 0)
            self.assertEqual((row["first"], row["status"]), ("associate", "applied"))
            if name == "None":
                self.assertEqual(row["visible"], [f"topic-{i:02}" for i in range(32, 0, -1)])
                self.assertEqual(row["next_topic"], "topic-31")
            else:
                self.assertEqual(row["visible"], ["topic-00"])
                self.assertEqual(row["next_topic"], "topic-01" if name == "offline" else None)
        self.assertEqual(rows, json.loads(Path(__file__).with_name("evidence").joinpath("follow-visible.json").read_text()))


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
