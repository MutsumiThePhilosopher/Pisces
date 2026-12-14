"""Check automatic local review without authorizing contact."""

from contextlib import closing
import json
import sqlite3
import time
import unittest

from concern import enable_reviews, from_ledger, review_once, review_plan
from ledger import Ledger
from prediction_replay import event
from test_replay import instance


def post(db, actor, kind, signal, version, at, topic="garden"):
    return db.ingest(event("follow_"+kind, f"{actor}-{topic}-{kind}-{version}",
                           dict(topic=topic, signal=signal), subject=actor, at=at, version=version))


def setup(db, actor, now, gap=10, topic="garden"):
    post(db, actor, "scope", "allowed", 1, now-100, topic)
    post(db, actor, "source", "online", 1, now-100, topic)
    for i in range(3):
        post(db, actor, "arrival", "arrival", i+1, now-(3-i)*gap, topic)


def experiment():
    now = 1700000000
    db = Ledger(":memory:")
    with closing(db.db):
        enable_reviews(db.db)
        setup(db, "cedar", now)
        setup(db, "linden", now, 20)
        setup(db, "cedar", now, 15, "music")
        post(db, "cedar", "source", "offline", 2, now)
        post(db, "cedar", "scope", "declined", 2, now, "music")
        post(db, "cedar", "scope", "allowed", 3, now, "music")
        result = []
        for tick in [0, 2, 3, 4, 5, 6, 7, 18, 19, 20, 60]:
            if tick == 4:
                post(db, "cedar", "source", "online", 3, now+tick)
            if tick == 5:
                post(db, "cedar", "arrival", "arrival", 4, now-10)
            if tick == 6:
                post(db, "cedar", "arrival", "arrival", 5, now+tick)
                post(db, "linden", "arrival", "arrival", 4, now+tick)
                post(db, "linden", "receipt", "delivered", 1, now+tick)
            if tick == 20:
                post(db, "cedar", "scope", "revoked", 2, now+tick)
                post(db, "cedar", "arrival", "arrival", 6, now+tick)
            review_once(db, now+tick, "timer")
            _, due = review_plan(db.db, now+tick)
            rows = db.db.execute("SELECT actor,topic,anchor FROM local_reviews WHERE reviewed=?", (now+tick,))
            result.append(dict(tick=tick, next_tick=due-now if due else None,
                               reviewed=[[a,t,b-now] for a,t,b in rows]))
        return result


class Reviews(unittest.TestCase):
    def test_recovery(self):
        rows = experiment()
        self.assertEqual([(r["tick"],r["reviewed"]) for r in rows if r["reviewed"]],
                         [(2,[["linden","garden",-20]]), (4,[["cedar","garden",-10]]),
                          (18,[["cedar","garden",6]])])
        self.assertEqual(rows[0]["next_tick"], 2)
        self.assertEqual(rows[5]["next_tick"], 18)

    def test_competition(self):
        db = Ledger(":memory:")
        with closing(db.db):
            enable_reviews(db.db)
            setup(db, "slow", 1000, 20)
            setup(db, "fast", 1000)
            for now in (1010, 1011, 1012):
                review_once(db, now, "timer")
            self.assertEqual(list(map(tuple, db.db.execute("SELECT actor,reviewed FROM local_reviews ORDER BY reviewed"))),
                             [("fast",1010), ("slow",1011)])
            self.assertEqual(from_ledger(db.db, 1012)["task"]["key"][0], "fast")

    def test_native_timer_and_restart(self):
        with instance("auto-follow") as run:
            db = Ledger(run.state/"control.sqlite3")
            with closing(db.db):
                setup(db, "cedar", int(time.time())+4)
            run.start(follow_review=True, attention="idle-recall")
            run.candidate(trigger="startup")
            state = run.wait(lambda s: s if s["local_review_count"] == 1 else None)
            self.assertEqual(state["effects"], [])
            run.candidate(trigger="timer")
            with closing(sqlite3.connect(f"file:{run.state / 'control.sqlite3'}?mode=ro", uri=True)) as audit:
                records = [json.loads(r[0]) for r in audit.execute("SELECT body FROM audit WHERE kind='follow_review'")]
                self.assertEqual([r["trigger"] for r in records], ["timer"])
                self.assertGreaterEqual(records[0]["at"], records[0]["expected"]+2)
                self.assertTrue(audit.execute("""
                    SELECT 1 FROM audit WHERE kind='idle_review' AND json_extract(body,'$.reason')='follow_review'
                    AND json_extract(body,'$.wake_at')=?
                """, (records[0]["expected"]+2,)).fetchone())
            run.kill()
            run.start(follow_review=True)
            run.candidate(trigger="startup", epoch=3)
            self.assertEqual(run.ask("status")["local_review_count"], 1)
            self.assertIsNotNone(run.ask("follow-up")["task"])
            run.kill()
            self.assertNotIn("local_review_count", run.start())


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
