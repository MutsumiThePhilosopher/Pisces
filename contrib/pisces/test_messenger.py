"""Local safety and reproducibility checks for the simulated UI."""

from archive_fixture import needs_fixture
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from messenger_lab import experiment
from messenger_teacher import auth_status, compare, parse

EVIDENCE = Path(__file__).parent / "evidence"


class MessengerTests(unittest.TestCase):
    @needs_fixture("messenger-lab.json")
    def test_replay(self):
        report = json.loads(json.dumps(experiment()))
        self.assertEqual(report, json.loads((EVIDENCE / "messenger-lab.json").read_text()))
        learned = report["evaluation"]["learned"]
        for name, row in learned.items():
            self.assertEqual(row["drafts"], 256 if name == "normal" else 0)
            self.assertEqual(row["blocked"], 256 if name == "race" else 0)

    @needs_fixture("messenger-session-answer.json", "messenger-session-result.json")
    def test_answer_only_scores_simulation(self):
        raw = (EVIDENCE / "messenger-session-answer.json").read_bytes()
        self.assertEqual(compare(raw), json.loads((EVIDENCE / "messenger-session-result.json").read_text()))
        for invalid in (raw.replace(b'draft', b'send'), b'{}', b'[]', raw + b' ' * 1024):
            with self.assertRaises(ValueError):
                parse(invalid)
        self.assertEqual(compare(raw.replace(b'exact', b'namesake'))["normal"]["drafts"], 0)

    def test_status_fails_closed(self):
        with patch("messenger_teacher.subprocess.run") as run:
            run.side_effect = subprocess.TimeoutExpired("codex", 8)
            self.assertFalse(auth_status())
            run.side_effect = None
            run.return_value = subprocess.CompletedProcess([], 0, "", "Logged in via another method")
            self.assertFalse(auth_status())


if __name__ == "__main__":
    unittest.main()
