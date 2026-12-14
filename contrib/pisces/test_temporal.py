"""Check the paired temporal experiments and the information available downstream."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from temporal_focus import TemporalFocus
from temporal_learning import trial
from temporal_replay import experiment, movie

EVIDENCE = Path(__file__).parent / "evidence"


class TemporalTests(unittest.TestCase):
    @needs_fixture("temporal-first.json")
    def test_paired_audio(self):
        result = experiment()
        self.assertEqual(result, json.loads((EVIDENCE / "temporal-first.json").read_text()))
        self.assertEqual(result["aligned"]["counts"]["hit"], 32)
        self.assertEqual(result["sound_only"]["counts"]["quiet"], 32)
        self.assertEqual(result["history_swapped"]["counts"]["other"], 32)

    @needs_fixture("temporal-learning.json")
    def test_prior_feedback(self):
        result = trial()
        self.assertEqual(result, json.loads((EVIDENCE / "temporal-learning.json").read_text()))
        self.assertEqual(result["competing"]["choices"]["learned"]["first"], 24)
        self.assertEqual(result["competing"]["choices"]["reversed"]["second"], 24)
        self.assertEqual(result["ambiguous"]["choices"]["learned"]["abstain"], 24)

    def test_keep_peak_frame_after_flash_ends(self):
        frames, _ = movie(127, "single", 1)
        np.testing.assert_array_equal(frames[0], frames[-1])
        focus = TemporalFocus()
        self.assertIsNone(focus.select([frames[-1]]*len(frames)))
        packet = focus.select(frames)
        x, y, right, bottom = packet["bounds"]
        np.testing.assert_array_equal(packet["pixels"], frames[packet["peak_index"]][y:bottom, x:right])
        self.assertFalse(np.array_equal(packet["pixels"], frames[-1][y:bottom, x:right]))


if __name__ == "__main__":
    unittest.main()
