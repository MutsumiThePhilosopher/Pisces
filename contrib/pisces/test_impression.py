"""Check split, anonymous operation decoding, and held-out grading."""

from archive_fixture import needs_fixture
from itertools import combinations
import json
from pathlib import Path
import unittest

from impression_reader import decode
from impression_replay import EXAMPLES, OPS, STATES, TEST, TRAIN, fit, grade, select, study


class ImpressionTests(unittest.TestCase):
    def test_split(self):
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        self.assertEqual(len(TRAIN), 8)
        self.assertEqual(len(TEST), 8)
        self.assertEqual(set(TRAIN + TEST), set(STATES))
        self.assertEqual(len(select(EXAMPLES, 9)), 4)
        self.assertEqual(select(EXAMPLES[-2:], 9), [])

    def test_no_evidence_or_scope(self):
        self.assertEqual(decode([[] for _ in OPS], 8, 0, 2)["status"], "ambiguous")
        model = fit(EXAMPLES)
        self.assertEqual(decode(model, 8, 0, 2)["status"], "unsupported")
        self.assertEqual(decode(model, 8, 3, 1)["status"], "scope")
        self.assertEqual(decode(model, 8, 7, 2)["ops"], [])

    def test_grader_discriminates(self):
        edits = [ops for k in (1, 2) for ops in combinations(OPS, k)]
        for state in TEST:
            for target in edits:
                for ops in edits:
                    self.assertEqual(grade(state, target, {"ops": ops}, 93401, 2), target == ops)

    @needs_fixture("impression.json")
    def test_isolated_replay(self):
        result = study()
        arms = result["arms"]
        self.assertEqual(arms["learned"]["totals"], dict(single=32, double=48, declined=0, wrong=0))
        self.assertEqual(arms["one_edit_scope"]["totals"]["declined"], 48)
        self.assertEqual(arms["zero"]["totals"]["declined"], 80)
        for row in result["random_pools"].values():
            self.assertEqual(len(row["frequent"]["indices"]), len(row["selected"]["indices"]))
        path = Path(__file__).with_name("evidence") / "impression.json"
        self.assertEqual(json.loads(json.dumps(result)), json.loads(path.read_text()))


if __name__ == "__main__":
    unittest.main()
