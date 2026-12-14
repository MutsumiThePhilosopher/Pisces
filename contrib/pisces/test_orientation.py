"""Local pixel associations after acoustic transfer."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from orientation_replay import study
from vm_senses import GuestView, LocalOrientation


class OrientationTests(unittest.TestCase):
    @needs_fixture("guest-orientation.json")
    def test_transfer(self):
        report = study()
        expected = Path(__file__).with_name("evidence")/"guest-orientation.json"
        self.assertEqual(report, json.loads(expected.read_text()))
        for name, rows in report.items():
            self.assertTrue(all(row["suggested"] is None for row in rows[:6]))
            for row in rows[6:14]:
                self.assertEqual(row["suggested"], row["target"])
                self.assertTrue(row["verified"])
            self.assertIsNone(rows[14]["suggested"])
            for row in rows[15:]:
                self.assertIs(row["verified"], False)
            if name != "fresh":
                for row in rows:
                    self.assertEqual(row["reference"], {0:1,1:0}.get(row["cue"]))
        for cold, warm, swapped in zip(*report.values()):
            self.assertEqual(cold, dict(warm, reference=None))
            if warm["suggested"] is not None:
                self.assertNotEqual(warm["suggested"], swapped["suggested"])

    def test_invalid_windows(self):
        with tempfile.TemporaryDirectory() as root:
            frame = Path(root)/"frame.ppm"
            Image.new("RGB", (64,64)).save(frame)
            view = GuestView()
            audio = Mock(offset=44, carry=b"")
            def read(_):
                audio.offset += 640
                return [dict(cluster=1)]
            audio.poll.side_effect = read
            def tick(now):
                view.sample(frame, audio, None, now)
                return len(view.orientation.history)
            self.assertEqual(tick(0), 0)
            self.assertEqual(tick(5), 1)
            audio.carry = b"partial"
            self.assertEqual(tick(10), 1)
            audio.carry = b""
            self.assertEqual(tick(20), 0)
            self.assertEqual(tick(25), 1)
            Image.new("RGB", (128,64)).save(frame)
            self.assertEqual(tick(30), 0)

    def test_ambiguous_and_reset(self):
        focus = LocalOrientation()
        frame = np.zeros((64,64,3), np.uint8)
        cue = [dict(cluster=0)]
        for _ in range(40):
            self.assertIsNone(focus.observe(frame, frame, cue))
        self.assertEqual(len(focus.history), 32)
        self.assertIsNone(focus.observe(frame, 255-frame, cue*2))
        self.assertEqual(len(focus.history), 32)
        self.assertIsNone(focus.observe(frame, 255-frame, cue))
        self.assertFalse(focus.history)
