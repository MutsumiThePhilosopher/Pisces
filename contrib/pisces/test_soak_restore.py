"""Test ordinary online backups and an interruption while projecting the last receipt."""
from contextlib import closing
from io import BytesIO
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from soak_restore import snapshot, verify_trajectory


class BackupTest(unittest.TestCase):
    def test_copy_during_wal_writes(self):
        with TemporaryDirectory() as home:
            root = Path(home)
            active, naive = root/"live", root/"bare"
            with closing(sqlite3.connect(active)) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE receipts(id INTEGER PRIMARY KEY, body TEXT)")
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                db.execute("INSERT INTO receipts VALUES(1,'done')")
                db.commit()
                shutil.copyfile(active, naive)
                target = snapshot(active, root/"backup")
                db.execute("INSERT INTO receipts VALUES(2,'next')")
                db.commit()
                for path, count in [(naive, 0), (target, 1), (active, 2)]:
                    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as fresh:
                        self.assertEqual(fresh.execute("PRAGMA integrity_check").fetchall(), [("ok",)])
                        self.assertEqual(fresh.execute("SELECT count(*) FROM receipts").fetchone()[0], count)

    def test_projection_lag_then_catchup(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE audit(seq INTEGER, kind TEXT, body TEXT)")
            db.execute("CREATE TABLE receipts(body TEXT)")
            stream = b''
            for i, (kind, content) in enumerate((("event", "start"), ("receipt", "done"),
                                                ("receipt", "later")), 1):
                db.execute("INSERT INTO audit VALUES(?,?,?)", (i, kind, content))
                if kind == "receipt":
                    db.execute("INSERT INTO receipts VALUES(?)", (content,))
                stream += json.dumps(dict(source="pisces-ledger", audit_seq=i, kind=kind,
                                          content=content)).encode()+b"\n"
            with self.assertRaisesRegex(ValueError, "incomplete"):
                verify_trajectory(db, BytesIO(stream[:-3]), 2)
            self.assertEqual(verify_trajectory(db, BytesIO(stream[:-3]), 1)["audit_through"], 2)
            self.assertEqual(verify_trajectory(db, BytesIO(stream), 2)["audit_through"], 3)
            with self.assertRaisesRegex(ValueError, "disagree"):
                verify_trajectory(db, BytesIO(stream.replace(b"done", b"cancelled")), 1)
