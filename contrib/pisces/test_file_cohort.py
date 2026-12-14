"""Score a copied cohort without trusting the directory labels."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from file_audit import score


class CohortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "original"
        subprocess.run([sys.executable, str(Path(__file__).with_name("file_replay.py")),
                        "--evidence", str(cls.root)], check=True, stdout=subprocess.DEVNULL)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.copy = shutil.copytree(self.root, Path(tmp.name) / "cases")

    def replace(self, src, dst):
        (self.copy / dst).rename(self.copy / ("saved-" + dst))
        shutil.copytree(self.copy / src, self.copy / dst)

    def evaluation(self, reason, count, verified):
        report = score(self.copy)["evaluation"]
        self.assertEqual(report["totals"]["eligible"], 9)
        self.assertEqual(report["totals"]["verified"], verified)
        self.assertEqual(report["reasons"][reason], count)

    def test_split_leak(self):
        self.replace("keyed-replay", "expiry")
        self.evaluation("duplicate_run", 1, 5)
        self.assertEqual(score(self.copy)["development"]["totals"]["verified"], 0)

    def test_duplicate_within_evaluation(self):
        self.replace("receipt", "revoked")
        self.evaluation("duplicate_run", 2, 4)

    def test_misplaced_query(self):
        (self.copy / "query-effect").rename(self.copy / "swap")
        (self.copy / "keyed-effect").rename(self.copy / "query-effect")
        (self.copy / "swap").rename(self.copy / "keyed-effect")
        self.evaluation("wrong_backend", 2, 3)

    def test_unreadable_effect(self):
        path, = (self.copy / "receipt" / "file-effects").glob("*.json")
        path.write_text("{")
        self.evaluation("invalid_archive", 1, 4)

    def test_wrong_filename(self):
        path, = (self.copy / "query-late" / "file-effects").glob("*.json")
        path.rename(path.with_suffix(".copy.json"))
        self.evaluation("foreign_file", 2, 4)

    def test_missing_control_artifacts(self):
        (self.copy / "pause" / "file-effects").rmdir()
        self.evaluation("invalid_archive", 1, 5)
        self.assertEqual(score(self.copy)["evaluation"]["totals"]["blocked"], 1)

    def test_corrupt_database(self):
        (self.copy / "keyed-effect" / "control.sqlite3").write_bytes(b"broken")
        self.evaluation("invalid_archive", 1, 4)
