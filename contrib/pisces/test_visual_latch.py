"""Check delivery, history clearing and receipt behavior independently."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from frame_click import FrameClick
from latch_replay import experiment, render
from visual_latch import VisualLatch


class LatchTests(unittest.TestCase):
    def setUp(self):
        self.base = (2, 2, bytes(12))
        self.flash = (2, 2, bytes([80])*12)
        self.gate = FrameClick(lambda: self.base, self.fail)
        self.latch = VisualLatch(self.gate)
        self.latch.feed(self.base)
        self.latch.read()

    def test_one_read(self):
        for frame in (self.flash, self.flash, self.base):
            self.latch.feed(frame)
        result = self.latch.read()
        self.assertEqual(result["changed_pixels"], 4)
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["current"], self.base)
        self.assertEqual(result["past"], self.flash)
        self.assertIsNone(self.latch.read())
        self.latch.feed(self.base)
        self.assertIsNone(self.latch.read()["past"])

    def test_boundary(self):
        self.latch.feed(self.flash)
        self.latch.feed((1,4,bytes(12)))
        self.assertIsNone(self.latch.read()["past"])
        grant = self.gate.grant("agent", self.base, (0,0,2,2), 5)
        ticket = self.gate.propose("agent", grant, 1, 1)
        with self.assertRaises(ValueError):
            self.latch.feed((1,1,b""))
        self.assertIsNone(self.latch.read())
        self.assertEqual(self.gate.apply("agent",ticket), "not_pending")

    @needs_fixture("latch-first.json", "latch.json")
    def test_replay(self):
        root = Path(__file__).parent/"evidence"
        data, costs = experiment(render())
        self.assertEqual(data, json.loads((root/"latch.json").read_text()))
        for mode, cases in json.loads((root/"latch-first.json").read_text()).items():
            for name, row in cases.items():
                self.assertEqual(row, {k:data[mode][name][k] for k in row})
        for key in ("dialog-1", "dot-1"):
            self.assertEqual(data["sparse"][key]["seen"], 1)
            self.assertEqual(data["latest"][key]["blocked"], 8)
            self.assertEqual(data["latched"][key]["seen"], 8)
        self.assertEqual(data["latched"]["faint-1"]["seen"], 1)
        self.assertFalse(data["latched"]["larger_distractor"]["seen"])
        self.assertTrue(data["full"]["larger_distractor"]["seen"])
        print(json.dumps(costs))
