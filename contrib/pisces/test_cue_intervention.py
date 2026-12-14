"""Require observed browser effects, matched controls and revocable local grants."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from cue_intervention import run


class CueTests(unittest.TestCase):
    @needs_fixture("cue-intervention.json")
    def test_intervention(self):
        rows = run()
        expected = Path(__file__).with_name("evidence")/"cue-intervention.json"
        self.assertEqual(rows, json.loads(expected.read_text()))
        self.assertEqual(len(rows),8)
        self.assertEqual(len({row["pcm"] for row in rows}),2)
        for row in rows:
            arms = row["results"]
            self.assertNotEqual(row["target"],row["opposite"])
            for name in ("normal","reordered","exchange"):
                point = row["opposite" if name=="exchange" else "target"]
                self.assertEqual(arms[name],dict(proposed=point,result="acknowledged",effect=point))
            for name in ("novel","empty","absent","unpaired"):
                self.assertEqual(arms[name],dict(proposed=None,result="abstained",effect=None))
            for name, result in (("stale","frame_changed"),("revoked","not_pending")):
                self.assertEqual(arms[name],dict(proposed=row["target"],result=result,effect=None))
