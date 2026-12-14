"""Positive replay and negative controls for the independent memory scorer."""

from archive_fixture import needs_fixture
from copy import deepcopy
from itertools import islice
import json
from pathlib import Path
import unittest

from consolidation_audit import score
from consolidation_collect import collect


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(islice(collect(), 4))

    @needs_fixture("consolidation-audit.json", "consolidation.json")
    def test_sweep(self):
        report = score(collect())
        expected = Path(__file__).with_name("evidence")/"consolidation-audit.json"
        self.assertEqual(report, json.loads(expected.read_text()))
        sweep = json.loads(expected.with_name("consolidation.json").read_text())["sweep"]
        for scenario in ("stable","reversal"):
            self.assertEqual(sum(s[scenario]["changed"] for s in report.values()), sweep["changed"])
            self.assertEqual([sum(s[scenario][arm]["cost"] for s in report.values())
                              for arm in ("experience","consolidated")], sweep[scenario])

    def test_missing(self):
        with self.assertRaisesRegex(ValueError, "missing cells"):
            score(self.rows)

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate cell"):
            score(self.rows + self.rows)

    def test_tamper(self):
        for key, path, replacement in (
                ("opportunity", ["frame","options"], ["rest"]),
                ("history mismatch", ["past",0,1], "confirmation_found"),
                ("unpaired", ["past",0,0], "substituted"),
                ("identity", ["receipt","candidate"], "other"),
                ("forecast", ["proposal","alternatives","check","p_found"], .99),
                ("decision", ["receipt","status"], "rejected"),
                ("effect", ["effects"], [["extra","check","confirmation_found"]])):
            with self.subTest(key=key):
                rows = deepcopy(self.rows)
                # Each emitted row is serialized separately in the raw trace.
                row = rows[-1] = deepcopy(rows[-1])
                for part in path[:-1]:
                    row = row[part]
                row[path[-1]] = replacement
                with self.assertRaisesRegex(ValueError, key):
                    score(rows)
