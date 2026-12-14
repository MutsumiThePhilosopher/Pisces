"""Compare blind orientation to the generator's hidden target."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from orientation_delay import palette, study
from vm_senses import LocalOrientation


class TimingTests(unittest.TestCase):
    @needs_fixture("orientation-delay-before.json", "orientation-delay.json")
    def test_replay(self):
        report = study(palette())
        base = Path(__file__).with_name("evidence")
        self.assertEqual(report, json.loads((base/"orientation-delay.json").read_text()))
        previous = json.loads((base/"orientation-delay-before.json").read_text())
        for phase, lag in (("first", "1"), ("second", "4")):
            result = report["paired"][phase]
            hits = result["outcomes"]["hit"]
            self.assertGreater(hits, .9 * sum(result["outcomes"].values()))
            self.assertGreater(hits, previous["paired"][phase]["outcomes"].get("hit", 0))
            self.assertEqual(result["lags"], {lag: hits})
            controls = report["shuffled"][phase]["outcomes"]
            self.assertGreater(controls["skip"], .95 * sum(controls.values()))

    def test_prediction_precedes_pixels(self):
        blank = np.zeros((64, 96, 3), dtype=np.uint8)
        for lag in (2, 3, 5, 6):
            rng = np.random.default_rng(410 + lag)
            cues = rng.integers(2, size=81)
            model = LocalOrientation()
            for i, key in enumerate(cues[:80]):
                frame = blank.copy()
                if i >= lag:
                    left = 64 * cues[i-lag]
                    frame[1:8, left:left+5] = 255
                model.observe(blank, frame, [dict(cluster=int(key))])
            prediction = model.predict(None)
            self.assertIsNotNone(prediction)
            self.assertEqual(prediction[1:], (lag, 0, 4*cues[80-lag]))
            # No change follows this prediction. Record a miss, without reranking.
            checked = model.observe(blank, blank, [])
            self.assertFalse(checked["changed"])
            self.assertEqual(checked["bounds"][0], 64*cues[80-lag])
            model.observe(blank, blank, [dict(cluster=0), dict(cluster=1)])
            self.assertIsNone(model.predict(None))
