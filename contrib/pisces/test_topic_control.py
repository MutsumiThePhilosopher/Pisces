from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import unittest

from autobiography import follow_episodes
from concern import from_ledger, review_plan, topic_control
from ledger import Ledger
from test_follow_memory import prepare, T
from test_follow_review import post
from test_memory_link import propose
from topic_replay import replay


def change(ledger, operation, version, time=T+2):
    return topic_control(ledger, dict(subject="cedar", topic="garden",
                                      operation=operation, after=version), time)


class Controls(unittest.TestCase):
    def test_pause_during_review(self):
        ledger = Ledger(":memory:")
        with closing(ledger.db):
            prepare(ledger)
            post(ledger, "cedar", "arrival", "arrival", 4, T+1)
            candidate = propose(ledger, T+1)
            self.assertEqual(candidate["action"], "associate")
            self.assertEqual(change(ledger, "pause", 1)["status"], "paused")
            self.assertEqual(ledger.settle(candidate["id"], T+2)["reason"], "follow_memory_changed")
            self.assertFalse(follow_episodes(ledger, T+2))
            self.assertEqual(review_plan(ledger.db, T+20), (None, None))
            self.assertEqual(change(ledger, "resume", 2, T+21)["status"], "overdue")
            self.assertIsNotNone(review_plan(ledger.db, T+21)[0])

    def test_reconnection_is_not_consent(self):
        for final in ("declined", "revoked"):
            ledger = Ledger(":memory:")
            with closing(ledger.db):
                prepare(ledger)
                change(ledger, "pause", 1)
                post(ledger, "cedar", "source", "offline", 2, T+3)
                post(ledger, "cedar", "source", "online", 3, T+4)
                post(ledger, "cedar", "scope", "allowed", 3, T+5)
                self.assertEqual(change(ledger, "show", None, T+5)["status"], "paused")
                post(ledger, "cedar", "scope", final, 4, T+6)
                post(ledger, "cedar", "scope", "allowed", 5, T+7)
                with self.assertRaises(ValueError):
                    change(ledger, "resume", 5, T+8)
                self.assertEqual(change(ledger, "show", None, T+8)["permission"], final)
                self.assertIsNone(from_ledger(ledger.db, T+8)["task"])

    def test_no_grant_by_resume(self):
        ledger = Ledger(":memory:")
        with closing(ledger.db):
            with self.assertRaises(ValueError):
                change(ledger, "resume", 0)
            post(ledger, "cedar", "scope", "resumed", 1, T)
            self.assertEqual(change(ledger, "show", None)["permission"], "unset")
            self.assertEqual(change(ledger, "allow", 1)["status"], "unknown")
            with self.assertRaises(ValueError):
                change(ledger, "revoke", 1)

    @needs_fixture("topic-control.json")
    def test_scoped_cli_across_restarts(self):
        actual = replay()
        self.assertEqual(actual["history_visible"], [1, 5])
        self.assertEqual(actual["paused_live_recall"], 0)
        self.assertEqual(actual["stale_edit"], "held")
        self.assertEqual(actual["other_topics"], [["cedar", "music"], ["linden", "garden"]])
        self.assertEqual(actual["statuses"], ["blocked", "overdue", "paused", "paused",
                                              "unknown", "waiting", "blocked", "blocked"])
        self.assertEqual(actual["hours_to_next"], 2)
        self.assertEqual(actual["source_status"], "offline")
        self.assertFalse(actual["any_outbound"] or actual["simulated_effects"])
        self.assertEqual(actual, json.loads((Path(__file__).parent/"evidence/topic-control.json").read_text()))
