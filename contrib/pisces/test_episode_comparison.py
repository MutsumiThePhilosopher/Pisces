"""Check recall against fixture identities and independently computed losses."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from episode_comparison import compare, freeze, study


class ComparisonTests(unittest.TestCase):
    @needs_fixture("episode-comparison.json")
    def test_matched_arms(self):
        rows = study()
        self.assertEqual(rows, json.loads(Path(__file__).with_name("evidence").joinpath("episode-comparison.json").read_text()))
        for row in rows.values():
            history = row["history"]
            last = history.rindex("0")+1
            self.assertEqual(row["anchor"]["item"], f"source-expectation-{last}")
            self.assertEqual(row["original"], "confirmation_missing")
            self.assertEqual(row["later"], f"source-confirmation-{last}")
            self.assertEqual(row["action"], "associate")
            for y, label in enumerate(("missing", "found")):
                scores = row[label]
                self.assertEqual(scores["ranked"]["retrieved"], 1)
                self.assertEqual(scores["latest"]["retrieved"], int(last == 8))
                self.assertEqual(scores["uniform"]["retrieved"], 1/8)
                self.assertEqual(scores["count"]["retrieved"], 0)
                self.assertEqual(scores["indexed_count"]["retrieved"], 1)
                errors = history.count(str(1-y))
                self.assertAlmostEqual(scores["uniform"]["brier"], (8+3*errors)/72, places=6)
                self.assertAlmostEqual(scores["count"]["brier"], ((1+errors)/10)**2, places=6)
                self.assertAlmostEqual(scores["ranked"]["brier"], (4 if y else 1)/9, places=6)
        self.assertLess(rows["early"]["found"]["count"]["brier"], rows["early"]["found"]["ranked"]["brier"])

    def test_no_report(self):
        replay = freeze([1]*8)
        self.assertIsNone(replay["report"])
        self.assertTrue(all(row["report"] is None for row in replay["samples"]))
        self.assertTrue(all(s["retrieved"] == 0 for s in compare(replay, "absent", 1).values()))

    def test_mismatched_report_does_not_score(self):
        replay = freeze([0, 1, 0, 1])
        replay["report"] = "source-confirmation-1"
        self.assertEqual(compare(replay, "source-expectation-3", 1)["ranked"]["retrieved"], 0)
