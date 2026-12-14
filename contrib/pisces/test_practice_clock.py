"""Preserve actual frame references and score the cost of incomplete coverage."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from practice import Practice
from practice_clock import study


class ClockTests(unittest.TestCase):
    def test_nearest_and_missing(self):
        frames = np.zeros((7, 48, 48, 3), dtype=np.uint8)
        frames[2, 12:24, 12:24] = 200
        model = Practice()
        ticks = [0, 50, 125, 150, 200, 250, 300]
        def rows(times):
            return list(model.timed_features(frames, times, period=100, samples=4))
        (item, vector), = rows(ticks)
        self.assertEqual(item["peak_index"], 2)
        (_, expected), = model.features(frames[::2])
        np.testing.assert_array_equal(vector, expected)
        self.assertEqual(rows([0, 50, 126, 150, 200, 250, 300]), [])
        for invalid in (ticks[1:], ticks[::-1], [0]*7, [False]+ticks[1:]):
            with self.assertRaises(ValueError):
                rows(invalid)

    @needs_fixture("practice-clock.json")
    def test_paired(self):
        rows = study()
        self.assertEqual(rows, json.loads(Path(__file__).with_name("evidence").joinpath("practice-clock.json").read_text()))
        for arms in rows.values():
            for arm in arms.values():
                for row in arm.values():
                    self.assertEqual(row["correct"]+row["abstained"]+row["wrong"], 24)
        def score(mode, arm):
            return sum(row["correct"] for row in rows[mode][arm].values())
        self.assertEqual(score("dense", "raw"), 0)
        self.assertEqual(score("dense", "periodic"), 96)
        self.assertEqual(score("irregular", "periodic"), 95)
        self.assertEqual(score("gap", "periodic"), 24)
        self.assertEqual(score("gap", "raw"), 96)
        self.assertEqual(rows["dense"]["periodic"]["stable"]["correct"], 24)
        for arm in ("frozen", "shuffled"):
            self.assertLess(score("dense", arm), 96)
