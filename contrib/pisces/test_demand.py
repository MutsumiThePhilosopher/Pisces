"""Confirm that workload evidence never confers permission to ask."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import tempfile
import unittest

from demand_replay import study
from preference_session import Interviews


class DemandTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"session.db"
        self.agent = Interviews(self.path)
        self.addCleanup(lambda: self.agent.db.close())

    def permit(self, revision):
        self.assertTrue(self.agent.update("a", revision, "permit", author="a", verified=True))

    def test_window_and_replay(self):
        self.assertFalse(self.agent.defer("a", 1, "first", 1))
        self.permit(1)
        self.assertTrue(self.agent.defer("a", 1, "first", 1))
        self.assertFalse(self.agent.defer("a", 1, "first", 10))
        self.assertFalse(self.agent.defer("a", 2, "newer", 10))
        self.assertTrue(self.agent.defer("a", 1, "future", 182))
        self.assertIsNone(self.agent.propose_from_history(181))
        self.assertIsNone(self.agent.propose_from_history(182))
        self.assertTrue(self.agent.defer("a", 1, "second", 182))
        issue = self.agent.propose_from_history(182)
        self.assertEqual(issue["person"], "a")
        self.assertIsNone(self.agent.propose_from_history(183))
        self.assertFalse(self.agent.defer("a", 1, "pending", 183))
        self.assertIsNone(self.agent.propose_from_history(242))
        self.assertFalse(self.agent.receive(issue, 243, author="a", verified=True, status="answered", slot="early"))
        self.assertEqual(self.agent.db.execute("SELECT count(*) FROM deferred_uses").fetchone()[0], 0)

    def test_scope(self):
        self.permit(1)
        for revision, stop in ((1,"withdraw"),(3,"decline")):
            for person in ("a","b"):
                if revision == 1 and person == "b":
                    self.agent.update(person, 1, "permit", author=person, verified=True)
                self.agent.defer(person, 1 if person=="b" else revision, "one", 5)
            self.assertTrue(self.agent.update("a", revision+1, stop, author="a", verified=True))
            self.agent.db.close()
            self.agent = Interviews(self.path)
            self.permit(revision+2)
            self.assertEqual([r[0] for r in self.agent.db.execute("SELECT person FROM deferred_uses")], ["b"])
        self.assertEqual(self.agent.propose_from_history(10, recent=True)["person"], "b")

    def test_revised_permit(self):
        self.permit(1)
        self.assertTrue(self.agent.defer("a", 1, "prior", 5))
        self.permit(2)
        self.assertIsNone(self.agent.propose_from_history(10, recent=True))

    @needs_fixture("interview-demand.json")
    def test_hidden_futures(self):
        result = study()
        self.assertEqual(result, json.loads((Path(__file__).parent/"evidence/interview-demand.json").read_text()))
        for mode in ("average", "recent"):
            choices = [[row["selected"] for row in result[s][mode]["trials"]]
                       for s in ("shift", "burst", "correction")]
            self.assertEqual(choices[0], choices[1])
            self.assertEqual(choices[1], choices[2])
        self.assertEqual(result["correction"]["recent"]["totals"]["accepted"], 0)
        self.assertEqual(result["quiet"]["average"]["totals"]["asked"], 0)
        self.assertEqual(result["quiet"]["recent"]["totals"]["asked"], 32)
