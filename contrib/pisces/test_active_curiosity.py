"""Bounded source choice, partial reads and offline browser feedback."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

import numpy as np

from active_curiosity import ActiveCuriosity
from active_curiosity_replay import run


class ActiveTests(unittest.TestCase):
    def trained(self):
        observer = ActiveCuriosity([0,1], 2)
        for i in range(16):
            observer.preview(0, np.full((12,12,3), 255*(i//2%2), np.uint8))
        return observer

    def test_ticket(self):
        observer = self.trained()
        for cost in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                observer.request(cost)
        self.assertIsNone(observer.request(.5))
        first = observer.request(.1)
        self.assertIsNone(observer.request(.1))
        frame = np.zeros((12,12,3), np.uint8)
        with self.assertRaises(ValueError):
            observer.preview(1, frame)
        with self.assertRaises(ValueError):
            observer.receive(dict(first, source=1), frame)
        self.assertEqual(observer.receive(first, frame)["actual"], first["predicted"])
        second = observer.request(.1)
        with self.assertRaises(ValueError):
            observer.receive(first, frame)
        observer.receive(second, frame)
        self.assertEqual(observer.remaining, 0)
        self.assertIsNone(observer.request(0))

    def test_lost(self):
        for frame in (None, np.zeros((24,24,3), np.uint8)):
            observer = self.trained()
            self.assertIsNone(observer.receive(observer.request(.1), frame))
            self.assertIsNone(observer.request(0))
            self.assertEqual(observer.remaining, 1)

    @needs_fixture("active-curiosity.json")
    def test_browser(self):
        report = run()
        evidence = Path(__file__).with_name("evidence")/"active-curiosity.json"
        self.assertEqual(report, json.loads(evidence.read_text()))
        for normal, swap in zip(report["normal"], report["swap"], strict=True):
            self.assertEqual(normal["initial"], swap["initial"])
            self.assertEqual(normal["novel"], swap["familiar"])
            self.assertNotEqual(normal["trace"][0][0], swap["trace"][0][0])
        for arm, rows in report.items():
            for row in rows:
                if arm in ("cost","shuffle"):
                    self.assertFalse(row["trace"])
                elif arm == "reversal":
                    (_, _, pred, actual), = row["trace"]
                    self.assertNotEqual(pred, actual)
                    self.assertGreater(row["remaining"], 0)
                else:
                    self.assertEqual(len(row["trace"]), 2 if arm=="limited" else 10)
                    self.assertEqual(row["remaining"], 0 if arm=="limited" else 6)
                    for key, _, pred, actual in row["trace"]:
                        self.assertEqual(key, row["novel"])
                        self.assertEqual(pred, actual)
