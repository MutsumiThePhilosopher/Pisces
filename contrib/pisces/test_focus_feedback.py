"""Test the scope and behavioral effect of slow-to-fast visual feedback."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from focus_replay import study
from frame_click import FrameClick
from visual_latch import VisualLatch


class FeedbackTests(unittest.TestCase):
    @needs_fixture("focus-feedback.json")
    def test_matched(self):
        report = study()
        self.assertEqual(report, json.loads(Path(__file__).with_name("evidence").joinpath("focus-feedback.json").read_text()))
        self.assertEqual([q["tile"] for q in report["queries"]], [1, 0])
        rows = report["results"]
        self.assertEqual(rows["feedback"]["hits"], 32)
        self.assertEqual(rows["feedback"]["false_alarms"], 0)
        self.assertEqual(rows["fixed"]["hits"], 16)
        self.assertEqual(rows["overlap"]["false_alarms"], 32)
        self.assertEqual(rows["masked"]["hits"], 0)
        self.assertEqual(rows["swapped"], rows["masked"])

    def test_one_window(self):
        latch = VisualLatch(FrameClick(self.fail, self.fail))
        base = (3, 1, bytes(9))
        small = (3, 1, bytes([255]*3+[0]*6))
        large = (3, 1, bytes([0]*3+[255]*6))
        area = (0, 0, 1, 1)
        with self.assertRaises(ValueError):
            latch.focus_next(area)
        latch.feed(base)
        latch.read()
        for bounds in ((False, 0, 1, 1), (0, 0, 4, 1), (1, 0, 1, 1)):
            with self.assertRaises(ValueError):
                latch.focus_next(bounds)
        latch.focus_next(area)
        with self.assertRaises(ValueError):
            latch.focus_next(area)
        for expected in (small, large):
            for frame in (large, small, base):
                latch.feed(frame)
            with self.assertRaises(ValueError):
                latch.focus_next(area)
            self.assertEqual(latch.read()["past"], expected)
        latch.focus_next(area)
        latch.feed((1, 3, bytes(9)))
        self.assertIsNone(latch.focus)
