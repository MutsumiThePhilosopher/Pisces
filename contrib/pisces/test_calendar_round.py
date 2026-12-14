"""Allocation is valid only for the participant and check that offered urgency."""
from contextlib import closing
from pathlib import Path
import tempfile
import unittest

from calendar_isolation import seed_folder, worker
from ledger import Ledger
from prediction_replay import NOW, event


class CalendarRound(unittest.TestCase):
    def folder(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)/"private"
        seed_folder(path, "local", 5, True)
        return path

    def test_peer_cannot_reuse_selection(self):
        left, right = self.folder(), self.folder()
        with worker(left) as a, worker(right) as b:
            self.assertEqual(a("offer", NOW), 5)
            self.assertFalse(b("check", NOW))
            self.assertTrue(a("check", NOW))
            self.assertEqual(b("offer", NOW), 5)
            self.assertTrue(b("check", NOW))

    def test_restart_loses_selection(self):
        path = self.folder()
        with worker(path) as ask:
            self.assertEqual(ask("offer", NOW), 5)
        with worker(path) as ask:
            self.assertFalse(ask("check", NOW))
            self.assertEqual(ask("offer", NOW), 5)
            self.assertTrue(ask("check", NOW))

    def test_expired_round_is_consumed(self):
        with worker(self.folder()) as ask:
            self.assertEqual(ask("offer", NOW), 5)
            self.assertFalse(ask("check", NOW+1))
            self.assertFalse(ask("check", NOW))
            self.assertEqual(ask("offer", NOW+1), 6)
            self.assertTrue(ask("check", NOW+1))

    def test_replacement_with_equal_urgency(self):
        for kind, value in (("expectation", dict(label="changed", due=NOW-5)),
                            ("grant", dict(action="check", allowed=True)),
                            ("health", dict(healthy=True)), ("note", dict(text="irrelevant"))):
            with self.subTest(kind=kind):
                path = self.folder()
                db = Ledger(path/"calendar.db")
                with closing(db.db), worker(path) as ask:
                    self.assertEqual(ask("offer", NOW), 5)
                    # A serialized fixture update between requests, with the worker idle.
                    db.ingest(event(kind, "replacement", value, version=2))
                    self.assertEqual(ask("check", NOW), kind == "note")
                    if kind != "note":
                        self.assertFalse(db.status()["effects"])
                        self.assertEqual(ask("offer", NOW), 5)
                        self.assertTrue(ask("check", NOW))
                    self.assertEqual(len(db.status()["effects"]), 1)
