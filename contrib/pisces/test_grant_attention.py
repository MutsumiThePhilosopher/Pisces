"""Verify action-specific grant provenance through early and late decisions."""
from archive_fixture import needs_fixture
import json
from pathlib import Path
import unittest

from grant_attention_replay import study


class GrantAttentionTests(unittest.TestCase):
    @needs_fixture("grant-attention-before.json", "grant-attention.json")
    def test_controller(self):
        root = Path(__file__).with_name("evidence")
        before = json.loads((root/"grant-attention-before.json").read_text())
        result = study()
        self.assertEqual(result, json.loads((root/"grant-attention.json").read_text()))
        for name, arms in result.items():
            mode, action = name.split("-")
            previous = [] if action == "check" else ["check"]
            self.assertNotEqual(before[name]["other"]["status"], "applied")
            for change, row in arms.items():
                with self.subTest(name=name, change=change):
                    self.assertEqual(row["visible"], before[name][change]["visible"])
                    self.assertEqual(row["visible"], arms["control"]["visible"])
                    slots = row["visible"]["workspace"]["broadcast"]
                    self.assertEqual(len(slots), 2)
                    self.assertTrue(all(set(s) == {"source","action","priority"} for s in slots))
                    self.assertEqual(row["refs"], ["allow-"+action, "healthy", "pending"])
                    if change in ("control", "other"):
                        self.assertTrue(row["active"])
                        self.assertEqual(row["status"], "applied")
                        self.assertEqual(row["effects"], previous+[action])
                        if action == "check":
                            self.assertEqual("continue" in row["remaining"], change == "control")
                    else:
                        self.assertEqual(row["effects"], previous)
                        self.assertEqual(row["status"], "cancelled" if mode=="early" else "rejected")
                        self.assertEqual(action in row["remaining"], change == "renew")
