"""Fictional people, permission revisions and delayed replies."""
from pathlib import Path
import tempfile
import unittest

from preference_session import Interviews


class InterviewBoundary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"people.db"
        self.agent = Interviews(self.path)
        self.addCleanup(lambda: self.agent.db.close())
        self.agent.update("1", 1, "permit", author="1", verified=True)
        self.agent.defer("1", 1, "request", 9)
        self.issue = self.agent.propose_from_history(10, recent=True)

    def answer(self, now, author="1", **changes):
        return self.agent.receive(self.issue | changes, now, author=author, verified=True,
                                  status="answered", slot="early")

    def test_expiry_survives_rollback(self):
        self.assertFalse(self.answer(70))
        self.agent.db.close()
        self.agent = Interviews(self.path)
        self.assertFalse(self.answer(69))
        self.assertEqual(self.agent.suggestion("1"), "hold")
        self.assertIsNone(self.agent.propose_from_history(11, recent=True))
        self.assertEqual(self.agent.db.execute("SELECT count(*) FROM deferred_uses").fetchone()[0], 0)
        self.assertTrue(self.agent.update("1", 2, "permit", author="1", verified=True))
        self.assertIsNone(self.agent.propose_from_history(11, recent=True))

    def test_mismatched_expiry(self):
        self.assertFalse(self.answer(70, ticket="other"))
        self.assertFalse(self.answer(70, author="2", person="2"))
        self.assertTrue(self.answer(69))

    def test_numeric_reply(self):
        self.assertFalse(self.answer(12, author=1, person=1))
        self.assertTrue(self.answer(12))

    def test_numeric_read(self):
        self.assertTrue(self.answer(12))
        self.assertEqual(self.agent.suggestion(1), "hold")
        self.assertEqual(self.agent.suggestion(True), "hold")
        self.assertEqual(self.agent.suggestion("1"), "early")

    def test_numeric_update(self):
        self.assertFalse(self.agent.update(1, 2, "withdraw", author=1, verified=True))
        self.assertTrue(self.answer(12))

    def test_numeric_demand(self):
        self.agent.update("1", 2, "permit", author="1", verified=True)
        self.assertFalse(self.agent.defer(1, 2, "another", 11))
        self.assertIsNone(self.agent.propose_from_history(12, recent=True))

    def test_invalid_clock(self):
        self.assertFalse(self.answer(12.5))
        self.assertTrue(self.answer(13))
