"""Separate the effect of a second historical frame from lower contrast."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from frame_click import FrameClick
from latch_replay import render, replay
from visual_latch import VisualLatch


def experiment():
    frames = render()
    report = {}
    for mode in ("latched", "sensitive", "pair", "both", "full"):
        cases = {}
        for signal in ("faint", "dialog"):
            for busy in (False, True):
                rows = [replay(frames, mode, phase, 1, signal, busy) for phase in range(2, 10)]
                cases[signal + ("_busy" if busy else "")] = {
                    key: sum(row[key] for row in rows) for key in ("seen", "blocked", "views")}
        report[mode] = cases
    return report


class Capacity(unittest.TestCase):
    def test_order_eviction_and_reset(self):
        latch = VisualLatch(FrameClick(self.fail, self.fail), capacity=2)
        base, small, middle, large = [(3, 1, bytes([80]*n+[0]*(9-n))) for n in (0, 3, 6, 9)]
        for frame in (base, middle, large, small, large, base):
            latch.feed(frame)
        self.assertEqual(latch.read()["history"], [middle, large])
        self.assertIsNone(latch.read())
        latch.feed(large)
        latch.feed((1, 3, bytes(9)))
        self.assertEqual(latch.read()["history"], [])

    @needs_fixture("latch-capacity.json")
    def test_controls(self):
        report = experiment()
        self.assertEqual(report, json.loads((Path(__file__).parent/"evidence/latch-capacity.json").read_text()))
        self.assertEqual(report["latched"]["faint"]["seen"], 1)
        self.assertEqual(report["sensitive"]["faint_busy"]["seen"], 2)
        self.assertEqual(report["pair"]["faint_busy"]["seen"], 1)
        self.assertEqual(report["pair"]["dialog_busy"]["seen"], 8)
        self.assertEqual(report["both"]["faint_busy"]["seen"], 8)
        for cases in report.values():
            self.assertTrue(all(case["blocked"] == 8 for case in cases.values()))


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
