"""Test private state changes separately from public urgency and revocation."""

from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest

from calendar_isolation import experiment, seed_folder, worker
from independent import allocate
from ledger import Ledger
from prediction_replay import NOW, event


class CalendarIsolation(unittest.TestCase):
    @needs_fixture("calendar-isolation.json")
    def test_paired(self):
        cases = experiment()
        expected = Path(__file__).with_name("evidence")/"calendar-isolation.json"
        self.assertEqual(cases, json.loads(expected.read_text()))
        original, hidden, public = (cases[key] for key in ("reference", "hidden_change", "public_change"))
        self.assertEqual(original["turns"], hidden["turns"])
        self.assertEqual(original["allocation_audit"], hidden["allocation_audit"])
        self.assertNotEqual(original["private_outcomes"][0], hidden["private_outcomes"][0])
        self.assertEqual(original["private_outcomes"][1], hidden["private_outcomes"][1])
        self.assertEqual([t["slot"] for t in original["turns"]], [0, 1, None])
        self.assertEqual([t["slot"] for t in public["turns"]], [1, 0, None])

    def test_revoked_between_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"private"
            seed_folder(path, "local", 5, True)
            with worker(path) as ask:
                self.assertEqual(ask("offer", NOW), 5)
            db = Ledger(path/"calendar.db")
            with closing(db.db):
                db.ingest(event("grant", "withdraw", dict(action="check", allowed=False), version=2))
            with worker(path) as ask:
                self.assertFalse(ask("check", NOW))
                self.assertIsNone(ask("offer", NOW))

    def test_bad_mount(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"private"
            seed_folder(path, "local", 5, True)
            (path/"peer.db").touch()
            with self.assertRaisesRegex(RuntimeError, "unexpected calendar files"):
                with worker(path) as ask:
                    ask("offer", NOW)

    def test_invalid_metadata(self):
        for invalid in ({0: True}, {1: 0}, {0: "label"}, {0: -1}):
            with self.assertRaises(ValueError):
                allocate(None, NOW, "shared", 1, invalid, self.fail)
