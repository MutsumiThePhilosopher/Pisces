import unittest

import numpy as np

from visual_readout import VisualReadout


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        self.base = np.zeros((320, 640, 3), np.uint8)
        self.view = self.base.copy()
        self.view[30:90, 335:585] = 240
        self.model = VisualReadout()
        self.yes = lambda: True

    def test_update_preserves_full_extent(self):
        self.assertIsNone(self.model.read(0, self.base, self.yes, self.fail))
        for t in (.32, .64):
            image = self.view.copy()
            if t > .32:
                image[55:60, 343:347] = 70
            out = self.model.read(t, image, self.yes, lambda a: a)
            self.assertEqual(out.shape, (84, 290, 3))
            self.assertFalse(np.shares_memory(out, image))
            self.assertTrue((out[12:72, 20:270] == image[30:90, 335:585]).all())

    def test_scope_change_drops_unread_patch(self):
        self.model.read(0, self.base, self.yes, self.fail)
        checks = iter((True, False))
        self.assertIsNone(self.model.read(.35, self.view, lambda: next(checks), self.fail))
        self.assertIsNone(self.model.attention.previous)
        self.model.read(.7, self.base, self.yes, self.fail)
        self.model.read(1., self.view, lambda: False, self.fail)
        self.assertIsNone(self.model.attention.previous)
