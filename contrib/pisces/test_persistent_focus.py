"""No labels are provided to the observer, even after prediction."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from persistent_focus import PersistentFocus
from silent_replay import sweep, trial


class FocusTests(unittest.TestCase):
    @needs_fixture("silent-baseline.json", "silent-focus.json")
    def test_replay(self):
        root = Path(__file__).with_name("evidence")
        for baseline, name in ((True, "silent-baseline"), (False, "silent-focus")):
            self.assertEqual(sweep(baseline), json.loads((root/(name+".json")).read_text()))

    def test_fresh_positions_and_reversal(self):
        for seed in range(85, 91):
            for swap in (False, True):
                result = trial(seed, swap, True)
                self.assertEqual(result["first_hit"], 4)
                self.assertGreater(result["switch_miss"], 0)
                self.assertEqual(result["late_hit"], 4)

    def test_subpixel_and_gap(self):
        model = PersistentFocus()
        blank = np.zeros((66, 67, 3), np.uint8)
        for i in range(3):
            self.assertEqual(model.observe(.25*i, blank), {})
        image = blank.copy()
        image[65,64:67] = 255
        self.assertTrue(np.array_equal(blank[::4,::4], image[::4,::4]))
        self.assertEqual(model.observe(.75, image)["look"], [2, 2])
        self.assertEqual(model.observe(1, image), {})
        self.assertEqual(model.observe(1.25, image)["checked"], dict(tile=[2, 2], stable=True))
        self.assertEqual(model.observe(1.5, blank)["look"], [2, 2])
        for stamp in (4, 4.25, 4.5):
            self.assertEqual(model.observe(stamp, blank), {})

    def test_short_flash_and_resize(self):
        model = PersistentFocus()
        blank = np.zeros((64, 64, 3), np.uint8)
        image = blank.copy()
        image[:8,:8] = 255
        for i in range(3):
            model.observe(.2*i, blank)
        self.assertIn("look", model.observe(.6, image))
        model.observe(.8, blank)
        self.assertFalse(model.observe(1, blank)["checked"]["stable"])
        model.observe(1.2, blank)
        self.assertNotIn("look", model.observe(1.4, image))
        self.assertEqual(model.observe(1.6, image[:32]), {})
        self.assertEqual(model.observe(1.8, 255-image[:32]), {})
