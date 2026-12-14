"""Adversarial checks on the scorer using disposable independent fixtures."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from file_audit import inspect, score


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name) / "cases"
        subprocess.run([sys.executable, str(Path(__file__).with_name("file_replay.py")),
                        "--evidence", str(cls.root)], check=True, stdout=subprocess.DEVNULL)
        cls.original = score(cls.root)

    def test_cohort(self):
        self.assertEqual(self.original["evaluation"]["totals"],
                         dict(eligible=9, proposed=11, selected=9, files=6, verified=5, blocked=2))
        self.assertEqual(self.original["evaluation"]["reasons"]["foreign_file"], 1)

    def test_missing_case(self):
        with tempfile.TemporaryDirectory() as empty:
            report = score(Path(empty))["evaluation"]
            self.assertEqual(report["totals"]["eligible"], 9)
            self.assertEqual(report["reasons"], {"missing_case": 11})

    def test_duplicate(self):
        directory = self.root / "keyed-effect" / "file-effects"
        original, = directory.glob("*.json")
        (directory / "duplicate.json").write_bytes(original.read_bytes())
        self.assertEqual(inspect(self.root, "keyed-effect")["reason"], "multiple_files")

    def test_replaced_receipt(self):
        with closing(sqlite3.connect(self.root / "receipt" / "control.sqlite3")) as db, db:
            db.execute("""UPDATE receipts SET body=json_set(body,'$.call_id','foreign')
                          WHERE json_extract(body,'$.action')='continue'""")
        self.assertEqual(inspect(self.root, "receipt")["reason"], "incomplete_accounting")

    def test_replaced_payload(self):
        with closing(sqlite3.connect(self.root / "consumed" / "control.sqlite3")) as db, db:
            db.execute("UPDATE file_signouts SET body=json_set(body,'$.payload.version',2)")
        self.assertEqual(inspect(self.root, "consumed")["reason"], "bad_binding")

    def test_control_leak(self):
        (self.root / "pause" / "file-effects" / "extra.json").write_text(json.dumps({}))
        self.assertEqual(inspect(self.root, "pause")["reason"], "control_failed")


if __name__ == "__main__":
    unittest.main()
