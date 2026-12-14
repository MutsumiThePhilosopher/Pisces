"""Exercise persistence, changed consent, late answers and actor separation."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import tempfile
import unittest

from preference_session import Interviews
from preference_session_replay import study


class InterviewTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name)/"session.db"
        self.agent = Interviews(self.path)
        self.addCleanup(lambda: self.agent.db.close())
        self.authorize(1)
        self.issue = self.agent.propose({"a": 2}, 10)

    def authorize(self, revision):
        self.assertTrue(self.agent.update("a", revision, "permit", author="a", verified=True))

    def reopen(self):
        self.agent.db.close()
        self.agent = Interviews(self.path)

    def receive(self, issue, now=12, **overrides):
        kwargs = dict(author="a", verified=True, status="answered", slot="late")
        return self.agent.receive(issue, now, **(kwargs | overrides))

    def test_reply_once(self):
        self.reopen()
        self.assertIsNone(self.agent.propose({"a": 5}, 11))
        for fields in ({"field": "other"}, {"revision": 2}, {"person": "b"}, {"ticket": "other"}):
            self.assertFalse(self.receive(self.issue | fields))
        self.assertFalse(self.receive(self.issue, verified=False))
        self.assertFalse(self.receive(self.issue, author="b"))
        self.assertTrue(self.receive(self.issue))
        self.assertFalse(self.receive(self.issue, slot="early"))
        self.reopen()
        self.assertEqual(self.agent.suggestion("a"), "late")
        self.assertEqual(self.agent.suggestion("b"), "hold")
        self.assertIsNone(self.agent.propose({"a": 8, "b": 15}, 30))

    def test_decline_and_reopen(self):
        self.assertTrue(self.receive(self.issue, status="declined", slot=None))
        self.reopen()
        self.assertIsNone(self.agent.propose({"a": 10}, 90))
        self.assertFalse(self.agent.update("a", 1, "permit", author="a", verified=True))
        self.authorize(2)
        fresh = self.agent.propose({"a": 1}, 91)
        self.assertFalse(self.receive(self.issue, now=92))
        self.assertTrue(self.receive(fresh, now=92))

    def test_expiry(self):
        self.assertFalse(self.receive(self.issue, now=9))
        self.assertFalse(self.receive(self.issue, now=70))
        self.assertIsNone(self.agent.propose({"a": 1}, 71))
        self.reopen()
        self.assertIsNone(self.agent.propose({"a": 1}, 90))

    def test_withdraw_after_answer(self):
        self.assertTrue(self.receive(self.issue))
        self.assertFalse(self.agent.update("a", 2, "withdraw", author="b", verified=True))
        self.assertEqual(self.agent.suggestion("a"), "late")
        self.assertTrue(self.agent.update("a", 2, "withdraw", author="a", verified=True))
        self.reopen()
        self.assertEqual(self.agent.suggestion("a"), "hold")
        self.assertIsNone(self.agent.propose({"a": 1}, 20))
        self.assertFalse(self.agent.update("a", 1, "declare", author="a", verified=True, slot="late"))
        self.assertEqual(self.agent.db.execute("SELECT slot,ticket FROM participants").fetchone()[:], (None, None))

    @needs_fixture("interviews.json")
    def test_paired(self):
        result = study()
        self.assertEqual(result, json.loads((Path(__file__).parent/"evidence/interviews.json").read_text()))
        for scenario, arms in result.items():
            for arm in arms.values():
                self.assertEqual(arm["totals"]["wrong"] + arm["totals"]["unauthorized"], 0)
            self.assertEqual(arms["value"]["totals"]["accepted"], 32 if scenario == "stable" else 0)
            self.assertEqual(arms["value"]["totals"]["cost"] < arms["first"]["totals"]["cost"],
                             scenario == "stable")


if __name__ == "__main__":
    unittest.main()
