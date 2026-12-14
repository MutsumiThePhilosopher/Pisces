"""Offline handover of a stopped local file workbench."""
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from cognition import decision_for
from prediction_replay import event
from file_replay import NOW, prepare
from file_workbench import FileGateway
from ledger import Ledger
from portable_replay import bundle_from_stopped_fixture, restore_fixture


class Handover(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.bundle = self.root / "bundle"
        self.target = self.root / "target"

    def pack(self, budget=3):
        ledger = Ledger(self.source / "control.sqlite3")
        with closing(ledger.db):
            candidate = prepare(ledger)
            FileGateway.open(ledger, self.source, "keyed", budget)
            self.assertEqual(ledger.settle(candidate["id"], NOW)["status"], "applied")
        bundle_from_stopped_fixture(self.source, self.bundle)

    def test_optimized(self):
        self.pack()
        subprocess.run([sys.executable, "-O", "-c",
                        "import sys; from pathlib import Path; from portable_replay import restore_fixture\n"
                        "restore_fixture(Path(sys.argv[1]), Path(sys.argv[2]))",
                        self.bundle, self.target], cwd=Path(__file__).parent, check=True)
        with closing(sqlite3.connect(self.target / "control.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT paused,budget FROM file_workbench").fetchone(), (1, 3))

    def test_missing_gate(self):
        ledger = Ledger(self.source / "control.sqlite3")
        ledger.db.close()
        bundle_from_stopped_fixture(self.source, self.bundle)
        with self.assertRaises(ValueError):
            restore_fixture(self.bundle, self.target)
        self.assertFalse(self.target.exists())

    def test_caps_survive_resume(self):
        self.pack()
        for cap, expected in [(0, 1), (1, 2), (9, 3), (None, 3)]:
            with self.subTest(cap=cap):
                target = self.root / str(cap)
                restore_fixture(self.bundle, target, remaining_budget=cap)
                ledger = Ledger(target / "control.sqlite3")
                with closing(ledger.db):
                    gate = FileGateway.open(ledger, target)
                    self.assertEqual(gate.gate_reason(), "file_paused")
                    self.assertEqual(gate.settings()["budget"], expected)
                    self.assertEqual(gate.signout_count(), 1)
                    gate.pause(NOW+1, False)
                    self.assertEqual(gate.gate_reason(), "file_budget_exhausted" if cap == 0 else None)
        with closing(sqlite3.connect(self.source / "control.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT paused,budget FROM file_workbench").fetchone(), (0, 3))

    def test_unlimited_source(self):
        self.pack(None)
        restore_fixture(self.bundle, self.target, remaining_budget=1)
        with closing(sqlite3.connect(self.target / "control.sqlite3")) as db:
            self.assertEqual(db.execute("SELECT paused,budget FROM file_workbench").fetchone(), (1, 2))

    def test_invalid_cap(self):
        self.pack()
        for cap in (True, -1, 1.5, 2**63 - 1):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                restore_fixture(self.bundle, self.target, remaining_budget=cap)
            self.assertFalse(self.target.exists())

    def test_existing_target(self):
        self.pack()
        self.target.mkdir()
        with self.assertRaises(FileExistsError):
            restore_fixture(self.bundle, self.target)
        self.assertEqual(list(self.target.iterdir()), [])

    def test_one_more_effect_then_restart(self):
        self.pack()
        restore_fixture(self.bundle, self.target, remaining_budget=1)
        for version in (2, 3):
            ledger = Ledger(self.target / "control.sqlite3")
            with closing(ledger.db):
                gate = FileGateway.open(ledger, self.target)
                now = NOW + version
                if version == 2:
                    gate.pause(now, False)
                ledger.ingest(event("expectation", f"next-{version}", {"label": "next", "due": now},
                                    version=version, at=now))
                view = ledger.snapshot("timer", now)
                check = ledger.propose(view, decision_for(view, "script"), now)
                self.assertEqual(check["action"], "check")
                self.assertEqual(ledger.settle(check["id"], now)["status"], "applied")
                view = ledger.snapshot("timer", now)
                if version == 2:
                    proposal = ledger.propose(view, decision_for(view, "script"), now)
                    self.assertEqual(proposal["action"], "continue")
                    self.assertEqual(ledger.settle(proposal["id"], now)["status"], "applied")
                else:
                    self.assertNotIn("continue", view["options"])
                    self.assertEqual(gate.gate_reason(), "file_budget_exhausted")
                self.assertEqual(len(list((self.target / "file-effects").glob("*.json"))), 2)

    def test_nested_manifest_is_a_witness(self):
        self.pack()
        (self.bundle / "file-effects" / "manifest.json").write_text("{}")
        with self.assertRaises(ValueError):
            restore_fixture(self.bundle, self.target)
        self.assertFalse(self.target.exists())
