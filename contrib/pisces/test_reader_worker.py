from contextlib import closing
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from reader_worker import Session
from resident_reader import Reader


def sample():
    image = Image.new("RGB", (218, 68), "white")
    font = ImageFont.truetype("DejaVuSans.ttf", 20)
    ImageDraw.Draw(image).text((10, 15), "Hello meeting", font=font, fill="black")
    return np.asarray(image)


class ReaderTests(unittest.TestCase):
    def test_prior_text_does_not_return_with_blank(self):
        with closing(Reader("eng")) as r:
            test = sample()
            self.assertEqual(r.read(test)[0], "Hello meeting")
            self.assertEqual(r.read(np.full_like(test, 255))[0], "")
            with self.assertRaises(ValueError):
                r.read(np.zeros((300,300,3), np.uint8))
        with self.assertRaises(RuntimeError):
            r.read(test)

    def test_expiry_and_reopen(self):
        with closing(Session("eng", idle=1)) as s:
            before = s.read(sample(), lambda: True)
            self.assertGreater(before["call_cpu_ns"], 0)
            proc = s.process
            again = s.read(sample(), lambda: True)
            self.assertEqual(s.starts, 1)
            self.assertEqual(proc.wait(timeout=6), 0)
            self.assertEqual(s.read(sample(), lambda: True)["text"], again["text"])
            self.assertEqual(s.starts, 2)
            new = s.process
        self.assertEqual(new.poll(), 0)

    def test_withdrawal_stops_before_publication(self):
        with closing(Session("eng")) as s:
            checks = iter((True, False))
            self.assertIsNone(s.read(sample(), lambda: next(checks)))
            self.assertIsNone(s.process)
            self.assertTrue(s.closed)
        with closing(Session("eng")) as s:
            self.assertIsNone(s.read(sample(), lambda: False))
            self.assertEqual(s.starts, 0)
