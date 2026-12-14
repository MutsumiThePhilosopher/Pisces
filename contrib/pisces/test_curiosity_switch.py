"""A learned context can acquire a new continuation."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from curiosity_switch import sweep, trial


class SwitchTests(unittest.TestCase):
    def test_switch_and_stop(self):
        for seed in range(180, 190):
            with self.subTest(seed=seed):
                row = trial(seed)
                self.assertGreater(row["changed"], 0)
                self.assertEqual(row["changed"], row["correct"])
                self.assertEqual(row["familiar"] + row["noise"], 0)
                self.assertGreater(row["remaining"], 0)
                self.assertEqual(row["remaining"] + row["changed"], 16)

    @needs_fixture("curiosity-switch.json")
    def test_sweep(self):
        report = sweep()
        self.assertEqual(report["cost"]["totals"]["remaining"], 640)
        self.assertEqual(report["switch"]["selected"], 40)
        self.assertEqual(report["switch"]["error_seeds"], [])
        self.assertLess(report["shuffle"]["selected"], report["switch"]["selected"])
        expected = Path(__file__).with_name("evidence") / "curiosity-switch.json"
        self.assertEqual(report, json.loads(expected.read_text()))
