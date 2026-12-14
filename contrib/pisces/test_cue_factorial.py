"""Check the interaction, matched controls and the swap's reversibility."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from cue_factorial import intervene, run
from cue_intervention import fit
from sound_replay import load


class FactorialTests(unittest.TestCase):
    def test_swaps(self):
        sounds = [np.pad(load(name), (4800, 4800)) for name in ("message-new-instant", "complete")]
        images = np.zeros((3, 96, 192, 3), dtype=np.uint8)
        images[1, 48:64, 16:32] = 255
        images[2, 48:64, 128:144] = 255
        state = fit(images, sounds, [1, 0]*6, False)
        for a in (False, True):
            for v in (False, True):
                changed = intervene(state, a, v)
                restored = intervene(changed, a, v)
                for i, center in enumerate(state[0].centers):
                    np.testing.assert_array_equal(changed[0].centers[i ^ a], center)
                    np.testing.assert_array_equal(restored[0].centers[i], center)
                    self.assertEqual(state[0].hear(sounds[i])[0], 1-i)
                for j, (key, mask) in enumerate(state[1].history):
                    self.assertEqual(changed[1].history[j][0], key ^ v)
                    self.assertEqual(restored[1].history[j][0], key)
                    np.testing.assert_array_equal(changed[1].history[j][1], mask)

    @needs_fixture("cue-factorial.json")
    def test_browser(self):
        rows = run()
        saved = Path(__file__).with_name("evidence")/"cue-factorial.json"
        self.assertEqual(rows, json.loads(saved.read_text()))
        self.assertEqual(len(rows), 8)
        self.assertEqual({(r["cue"], r["first"]) for r in rows}, {(0,0),(0,1),(1,0),(1,1)})
        for row in rows:
            arms = row["results"]
            self.assertNotEqual(row["target"], row["opposite"])
            for mode in ("original", "joint", "acoustic", "visual"):
                point = row["target" if mode in ("original", "joint") else "opposite"]
                self.assertEqual(arms[mode], dict(result="acknowledged", proposed=point, effect=point))
            self.assertEqual(arms["erased"], dict(result="abstained", proposed=None, effect=None))
            self.assertEqual(arms["revoked"], dict(result="not_pending", proposed=row["target"], effect=None))
