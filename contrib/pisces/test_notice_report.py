from archive_fixture import needs_fixture
import json
from pathlib import Path
import tempfile
import unittest

from notice_capture import schedule
from notice_report import report


class NoticeResults(unittest.TestCase):
    @needs_fixture("notice-evaluation.json")
    def test_registered_summary(self):
        root = Path(__file__).parent
        results = json.loads((root/"evidence/notice-evaluation.json").read_text())
        plan = json.loads((root/"notice_protocol.json").read_text())
        for key in ("localized", "unmatched", "exact_readings"):
            self.assertTrue(results[key])
        self.assertEqual(results["requests"], 120)
        self.assertEqual(results["localized"]["review"], 118)
        self.assertEqual(results["localized"]["no_study"], 108)
        self.assertEqual(results["exact_readings"]["tracked"], 79)
        self.assertEqual(results["exact_readings"]["center"], 83)
        self.assertEqual(results["sessions"]["dunst-9067"]["content"]["tracked"]["exact"], 0)
        for server, seed, _, _ in plan["evaluation"]:
            name = f"{server}-{seed}"
            record = results["sessions"][name]
            self.assertEqual(len(list(schedule(seed, 20))), 40)
            self.assertEqual(record["content"]["shifted"]["exact"], 0)

    def test_empty_archive_does_not_report_success(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                report(Path(root))
