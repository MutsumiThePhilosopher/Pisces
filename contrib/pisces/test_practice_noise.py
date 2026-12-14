"""Check relative noise rejection and preserve failure on faint genuine pulses."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from practice import Practice
from practice_noise import compare


class PracticeNoise(unittest.TestCase):
    def test_faint_pulse_limit(self):
        def descriptor(level, floor):
            frames = np.zeros((18, 48, 48, 3), dtype=np.uint8)
            frames[2, 12:24, 12:24] = 200
            frames[8, 12:24, 12:24] = level
            (_, vector), = Practice(relative_floor=floor).features(frames)
            return vector
        self.assertFalse(np.array_equal(descriptor(1, 0), descriptor(0, 0)))
        np.testing.assert_array_equal(descriptor(1, .01), descriptor(0, .01))
        self.assertGreater(descriptor(2, .01)[-1], descriptor(0, .01)[-1])
        with self.assertRaises(ValueError):
            descriptor(1, 1)

    @needs_fixture("practice-noise.json")
    def test_offline_layout(self):
        expected = Path(__file__).with_name("evidence")/"practice-noise.json"
        result = compare()
        self.assertEqual(result, json.loads(expected.read_text()))
        for arm in result.values():
            rows = [row for case in arm["families"].values() for row in case["held_out"]]
            self.assertEqual(len(rows), 36)
            self.assertEqual(sum(row["target"] is not None for row in rows), 24)
            self.assertEqual(arm["changed"], sum(row["changed"] is True for row in rows))
