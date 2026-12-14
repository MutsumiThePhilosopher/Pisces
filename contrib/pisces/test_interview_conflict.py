"""Verified updates with tied revision numbers in the fictional interview store."""
from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

from preference_session import Interviews


def update(agent, value, revision=2):
    kind, slot = ("declare", value) if value in ("early", "late") else (value, None)
    return agent.update("a", revision, kind, author="a", verified=True, slot=slot)


def trial(first, second):
    with tempfile.TemporaryDirectory() as root:
        path = Path(root)/"people.db"
        agent = Interviews(path)
        with closing(agent.db):
            update(agent, first)
            if first == "permit":
                agent.defer("a", 2, "request", 9)
            issue = agent.propose({"a": 5}, 10)
            update(agent, second)
        agent = Interviews(path)
        with closing(agent.db):
            update(agent, first)
            pending = agent.db.execute("SELECT count(*) FROM deferred_uses").fetchone()[0]
            accepted = bool(issue) and agent.receive(issue, 11, author="a", verified=True,
                                                     status="answered", slot="late")
            suggestion = agent.suggestion("a")
            asked = agent.propose({"a": 5}, 12) is not None
            update(agent, "early", 3)
            update(agent, "withdraw", 2)
            return dict(suggestion=suggestion, deferred=pending, asked=asked,
                        accepted=accepted, corrected=agent.suggestion("a"))


def study():
    return {f"{first}-{second}": trial(first, second)
            for a, b in (("permit", "withdraw"), ("permit", "decline"), ("early", "withdraw"),
                         ("late", "decline"), ("early", "late"))
            for first, second in ((a, b), (b, a))}


class InterviewConflicts(unittest.TestCase):
    @needs_fixture("interview-conflict.json")
    def test_orders(self):
        report = study()
        for name, row in report.items():
            with self.subTest(name=name):
                self.assertEqual(row, dict(suggestion="hold", deferred=0, asked=False,
                                           accepted=False, corrected="early"))
        self.assertEqual(report, json.loads(Path(__file__).with_name("evidence").joinpath("interview-conflict.json").read_text()))

    def test_duplicates_and_unverified(self):
        agent = Interviews(":memory:")
        with closing(agent.db):
            self.assertTrue(update(agent, "permit"))
            issue = agent.propose({"a": 2}, 10)
            self.assertFalse(update(agent, "permit"))
            for author, verified in (("b", True), ("a", False)):
                self.assertFalse(agent.update("a", 2, "withdraw", author=author, verified=verified))
            self.assertTrue(agent.receive(issue, 11, author="a", verified=True, status="answered", slot="early"))
            self.assertFalse(update(agent, "early"))
            self.assertEqual(agent.suggestion("a"), "early")
            self.assertTrue(update(agent, "withdraw"))
            self.assertEqual(agent.suggestion("a"), "hold")
            self.assertFalse(update(agent, "withdraw"))


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
