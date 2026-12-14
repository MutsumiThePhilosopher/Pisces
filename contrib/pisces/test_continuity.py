"""Distinguish absent observations, unsigned work and unresolved file dispatch."""

from contextlib import closing
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from continuity import resume
from file_replay import CRASH_EXIT, NOW, counts, prepare
from file_workbench import FileGateway
from ledger import Ledger


class ContinuityTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)
        self.path = self.state / "control.sqlite3"

    def test_unsigned(self):
        db = Ledger(self.path)
        with closing(db.db):
            self.assertIsNone(resume(db, None, NOW-2)["gap"])
            proposal = prepare(db)
        db = Ledger(self.path)
        with closing(db.db):
            report = resume(db, None, NOW+90)
            self.assertEqual(report["gap"], dict(coverage="unknown", last_record=NOW,
                                                resumed_at=NOW+90, clock_reversed=False))
            self.assertEqual(report["before"], dict(unsigned=1, open_files={}))
            self.assertEqual(report["after"], report["before"])
            self.assertEqual(db.settle(proposal["id"], NOW+90)["reason"], "old_epoch")

    def test_missing_marker_and_reversed_clock(self):
        Ledger(self.path).db.close()
        db = Ledger(self.path)
        with closing(db.db):
            self.assertIsNone(resume(db, None, NOW)["gap"]["last_record"])
        db = Ledger(self.path)
        with closing(db.db):
            self.assertTrue(resume(db, None, NOW-20)["gap"]["clock_reversed"])

    def crash(self, point):
        state = self.state / "crash"
        state.mkdir(mode=0o700)
        script = Path(__file__).with_name("file_replay.py")
        result = subprocess.run([sys.executable, script, "--crash", state, "query", point], timeout=15)
        self.assertEqual(result.returncode, CRASH_EXIT)
        db = Ledger(state / "control.sqlite3")
        with closing(db.db):
            gate = FileGateway.open(db, state)
            before = counts(db.db, state)
            report = resume(db, gate, NOW+1)
            after = counts(db.db, state)
            self.assertEqual(before["dispatch_attempts"], after["dispatch_attempts"])
            self.assertEqual(before["files"], after["files"])
            self.assertEqual(report["before"], dict(unsigned=0, open_files={"signed": 1}))
            return report["after"]["open_files"], after["receipts_consumed"]

    def test_ambiguous(self):
        self.assertEqual(self.crash("after-signout"), ({"unknown": 1}, 0))

    def test_witness(self):
        self.assertEqual(self.crash("after-effect"), ({}, 1))


if __name__ == "__main__":
    unittest.main()
