"""Test the live frame path, delayed writes and held-out clip accounting."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from practice import Practice
from practice_replay import RHYTHMS, render, selected_index


class PracticeTests(unittest.TestCase):
    def test_interval_and_capacity(self):
        learner = Practice(4, 2, smooth=True)
        vector = np.ones(13)
        for _ in range(3):
            learner.observe(vector, True)
        self.assertIsNone(learner.choose([(1, vector)]))
        learner.observe(vector, True)
        self.assertEqual(learner.choose([(1, vector)]), 1)
        self.assertFalse(learner.pending)
        for i in range(20):
            learner.observe(np.eye(13)[i%13], False)
        self.assertEqual(len(learner.centers), 2)
        with self.assertRaises(ValueError):
            learner.observe(np.full(13, np.nan), True)

    def test_pixel_reversal(self):
        model = Practice(smooth=True)
        scene, points = render(11111, RHYTHMS[:2])
        for phase in range(2):
            for i in range(16):
                frames, _ = render(22000+phase*100+i, [RHYTHMS[i%2]])
                model.feedback(frames, i%2 == phase)
            self.assertEqual(selected_index(model.select(scene), points), phase)
        scores = model.scores.copy()
        model.feedback(scene, True)
        self.assertEqual(model.scores, scores)
        self.assertFalse(model.pending)
        self.assertIsNone(model.select([scene[0]]*len(scene)))

    @needs_fixture("practice.json")
    def test_audit(self):
        data = json.loads((Path(__file__).parent / "evidence/practice.json").read_text())
        for row in data.values():
            for name, record in row.items():
                self.assertEqual(len(record["trace"]), 24)
                self.assertEqual(len(record["scores"]), 7)
                self.assertTrue(all(sum(counts.values()) == 24 for counts in record["scores"].values()))
                self.assertEqual(len(record["errors"]), 168-sum(c.get("correct", 0) for c in record["scores"].values()))
            self.assertEqual(row["periodic"]["scores"]["novel_reversal"]["abstain"], 24)


if __name__ == "__main__":
    unittest.main()
