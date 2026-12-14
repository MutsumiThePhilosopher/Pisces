import unittest

import numpy as np

from recent_readout import RecentReadout
from visual_shape import ShapedReadout


def yes():
    return True


class RecentTests(unittest.TestCase):
    def scene(self, mode):
        a = np.zeros((160, 320, 3), np.uint8)
        b = a.copy()
        b[10:60, 160:300] = 255
        c = b.copy()
        c[15:18, 170:176] = 100
        c[100:104, 5:10] = 240
        model = RecentReadout(mode)
        for i in range(12):
            self.assertIsNone(model.select(i*.4, a, yes))
        ticket, patch = model.select(4.8, b, yes)
        self.assertEqual(patch.shape, (50, 140, 3))
        return model, ticket, b, c

    def test_only_evidence_at_this_position_can_help(self):
        for mode, text, expected in (("masked", "sample", (3, 0)), ("shift", "sample", (3, 0)),
                                     ("read", "", (3, 0)), ("read", "sample", (0, 5))):
            model, ticket, _, frame = self.scene(mode)
            self.assertTrue(model.accept(ticket, text, 91, yes))
            self.assertFalse(model.accept(ticket, text, 91, yes))
            choice, _ = model.select(5.2, frame, yes)
            self.assertEqual(choice.tile, expected, mode)
            self.assertNotIn("sample", repr(model.recent))

    def test_withdraw_or_resume_late(self):
        model, ticket, screen, frame = self.scene("read")
        self.assertFalse(model.accept(ticket, "words", 98, lambda: False))
        self.assertIsNone(model.previous)
        self.assertIsNone(model.select(5.2, screen, yes))
        self.assertFalse(model.accept(ticket, "words", 98, yes))
        other, _ = model.select(5.6, frame, yes)
        self.assertIsNone(model.select(7.1, screen, yes))
        self.assertFalse(model.accept(other, "words", 98, yes))
        self.assertFalse(model.recent)

    def test_previous_policy_and_crop_are_unchanged(self):
        recent, old = RecentReadout("masked"), ShapedReadout()
        frame = np.zeros((160, 300, 3), np.uint8)
        rng = np.random.default_rng(1421)
        for i in range(30):
            y, x = rng.integers([120, 260])
            frame[y:y+38, x:x+37] = rng.integers(80, 256)
            shown = old.read(i*.4, frame, yes, lambda pixels: pixels)
            new = recent.select(i*.4, frame, yes)
            if shown is None:
                self.assertIsNone(new)
            else:
                np.testing.assert_array_equal(shown, new[1])
