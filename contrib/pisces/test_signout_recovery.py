"""Cold recovery checks must precede dispatch and receipt consumption."""
from archive_fixture import needs_fixture
from contextlib import closing
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from continuity import resume
from file_replay import NOW, prepare
from file_workbench import FileGateway
from ledger import Ledger
from signout_replay import study


class SignoutTests(unittest.TestCase):
    @needs_fixture("signout-after.json", "signout-before.json")
    def test_replay(self):
        root = Path(__file__).with_name("evidence")
        before = json.loads((root/"signout-before.json").read_bytes())
        results = study()
        self.assertEqual(results, json.loads((root/"signout-after.json").read_bytes()))
        for name, row in results.items():
            with self.subTest(name=name):
                self.assertEqual(row["gap"], "unknown")
                if name in ("clean", "written", "received"):
                    self.assertEqual(row, before[name])
                    self.assertEqual(row["consumed"], 1)
                    self.assertEqual(row["new_dispatches"], int(name == "clean"))
                else:
                    self.assertEqual(before[name]["files"], 1)
                    self.assertEqual(row["files"], int(name == "changed_after_receipt"))
                    self.assertEqual(row["reason"], "file_signout_unverified")
                    self.assertEqual((row["new_dispatches"], row["consumed"]), (0, 0))

    def test_no_access_on_bad_binding(self):
        for fault in ("invalid_json", "invalid_journal", "foreign_key", "paired_edit", "changed_time"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                path = folder/"control.sqlite3"
                ledger = Ledger(path)
                with closing(ledger.db):
                    gate = FileGateway.open(ledger, folder, "keyed")
                    resume(ledger, gate, NOW-2)
                    candidate = prepare(ledger)
                    def stop(point):
                        if point == "after-signout":
                            raise InterruptedError
                    gate.checkpoint = stop
                    with self.assertRaises(InterruptedError):
                        ledger.settle(candidate["id"], NOW)
                    with ledger.db as db:
                        if fault == "invalid_json":
                            db.execute("UPDATE file_signouts SET body='{'")
                        if fault == "invalid_journal":
                            db.execute("UPDATE audit SET body='{' WHERE kind='file_signed'")
                        if fault == "foreign_key":
                            db.execute("UPDATE file_signouts SET body=json_set(body,'$.key','other')")
                        if fault == "paired_edit":
                            db.execute("UPDATE file_signouts SET body=json_set(body,'$.payload.version',9)")
                            db.execute("""UPDATE audit SET body=json_set(body,'$.payload.version',9)
                                          WHERE kind='file_signed'""")
                        if fault == "changed_time":
                            db.execute("UPDATE audit SET body=json_set(body,'$.at',?) WHERE kind='file_signed'",
                                       (NOW+1,))
                ledger = Ledger(path)
                with closing(ledger.db):
                    gate = FileGateway.open(ledger, folder)
                    gate.world.lookup = Mock(side_effect=AssertionError("unexpected lookup"))
                    gate.world.execute = Mock(side_effect=AssertionError("unexpected write"))
                    report = resume(ledger, gate, NOW+2)
                    self.assertEqual(report["after"]["open_files"], {"unknown": 1})
                    self.assertIsNone(ledger.receipt(candidate["id"]))
