"""Replay the original transfer errors and separately check browser clicks."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from practice_browser import run


class PracticeBrowserTests(unittest.TestCase):
    @needs_fixture("practice-browser-first.json", "practice-browser.json")
    def test_transfer_and_clicks(self):
        data = run()
        root = Path(__file__).with_name("evidence")
        self.assertEqual(data, json.loads((root/"practice-browser.json").read_text()))
        for family, result in data.items():
            self.assertEqual(sum(result["feedback"]), 6)
            clicks = result.pop("held_out")
            self.assertEqual(len(clicks), 12)
            for row in clicks:
                if row["chosen"] is None:
                    self.assertIsNone(row["changed"])
                else:
                    self.assertEqual(row["changed"], row["chosen"] == row["target"])
            for scores in result["trace"].values():
                for arm in scores.values():
                    self.assertEqual(arm["correct"] + len(arm["errors"]), 12)
        self.assertEqual(data, json.loads((root/"practice-browser-first.json").read_text()))
        novel = data["novel"]["trace"]["12"]
        self.assertLess(novel["transfer"]["correct"], novel["cold"]["correct"])
        extra = data["extra"]["trace"]["4"]
        self.assertGreater(extra["transfer"]["correct"], extra["frozen"]["correct"])
