from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from coupled_attention import Focus, traces
from coupled_replay import GRU, histories, PATTERNS, render


class CoupledTests(unittest.TestCase):
    def test_paired_histories(self):
        states = np.arange(36).reshape(12, 3)
        for gap in (2, 6, 10):
            x, y = histories(states, 22, 24, gap)
            np.testing.assert_array_equal(x[::2, 0], x[1::2, 2])
            np.testing.assert_array_equal(x[::2, 2], x[1::2, 0])
            np.testing.assert_array_equal(x[::2, 1], x[1::2, 1])
            np.testing.assert_array_equal(x[::2, 3:], x[1::2, 3:])
            np.testing.assert_array_equal(y, np.tile([0, 1], 24))

    def test_query_lifetime(self):
        frames, _ = render(4858, PATTERNS[:2])
        candidates = traces(frames)
        model = GRU(1, 12, 67)
        focus = Focus(model)
        focus.write(np.ones(12))
        self.assertIsNone(focus.select([]))
        self.assertIsNone(focus.query)
        for item, signal in candidates:
            focus.write(model.forward(signal[None])[0][0])
            self.assertIs(focus.select(candidates), item)
            self.assertIsNone(focus.query)
        focus.write(np.ones(12))
        with self.assertRaises(ValueError):
            focus.write(np.full(12, np.nan))
        self.assertIsNone(focus.query)

    @needs_fixture("coupled.json")
    def test_scoring(self):
        reports = json.loads((Path(__file__).parent/"evidence/coupled.json").read_text())
        for seed in reports.values():
            for model in seed.values():
                for row in model.values():
                    self.assertEqual(row["masked"]["selected"], 24)
                    for arm in row.values():
                        self.assertEqual(arm["pairs"] + len(arm["failures"]), 24)
                        recovered = sum(int(a == 0)+int(b == 1) for _, a, b in arm["failures"])
                        self.assertEqual(arm["selected"], 2*arm["pairs"]+recovered)
                    for name in ("masked", "swapped"):
                        self.assertEqual(row[name]["context_correct"], row["projection"]["context_correct"])


if __name__ == "__main__":
    unittest.main()
