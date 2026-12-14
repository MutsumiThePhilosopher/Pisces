"""Check packed pixels and the time boundary between onset and identification."""
import struct
import unittest

import numpy as np

from desktop_observer import Observer, pixels, visual_policy


class DesktopTests(unittest.TestCase):
    def test_visual_review_is_optional(self):
        from persistent_focus import PersistentFocus
        from revisit_focus import RevisitFocus
        self.assertIsInstance(visual_policy(), PersistentFocus)
        model = visual_policy(True)
        self.assertIsInstance(model, RevisitFocus)
        blank = np.zeros((72, 72, 3), np.uint8)
        new = blank.copy()
        new[15:18, 40:60] = 255
        model.observe(0, blank)
        self.assertEqual(model.observe(.33, new), {"look": [0, 1]})
        self.assertEqual(model.observe(.66, blank), {})

    def test_stride(self):
        for bits in (24, 32):
            h = [100, 7, 2, 24, 2, 2, 0, 0, 32, 0, 8, bits, 8, 5,
                 0xff0000, 0xff00, 255, 8, 256, 0, 2, 2, 0, 0, 0]
            raw = struct.pack(">25I", *h) + bytes(range(16))
            self.assertEqual(pixels(raw)[1, 0].tolist(), [10, 9, 8])
            self.assertEqual(pixels(raw)[0, 1, 2], bits//8)
            with self.assertRaises(ValueError):
                pixels(raw[:-1])

    def test_delayed_identification(self):
        obs = Observer()
        image = np.zeros((96, 128, 3), np.uint8)
        self.assertEqual(list(obs.see(0, image)), [])
        for i in range(50):
            samples = np.arange(320) + i*320
            block = np.sin(2*np.pi*440*samples/16000) * (6000 if 15 <= i < 25 else 0)
            obs.feed(block.astype("<i2").tobytes(), (i+1)*.02)
            if i == 19:
                image = image.copy()
                image[:8,:8] = 255
                self.assertEqual(list(obs.see(.4, image)), [])
        first, second = list(obs.see(.99, image))
        self.assertEqual(first, dict(t=.4, changed=64, tiles=[[0, 0]], clusters=[0], focus=None))
        self.assertEqual(second, dict(t=.99, changed=0, tiles=[], clusters=[], focus=None))
        self.assertFalse(obs.frames)

    def test_gap(self):
        obs = Observer()
        frame = np.zeros((32, 32, 3), np.uint8)
        for t in (0, .3, .6):
            list(obs.see(t, frame))
        self.assertEqual(len(obs.orientation.history), 2)
        self.assertEqual(list(obs.see(3, frame)), [])
        self.assertFalse(obs.orientation.history)
