"""Offline journal for one common decision and independent, exact presentation receipts."""

from contextlib import contextmanager
from hashlib import sha256
import sqlite3

from shadow import encode, project


class Stale(ValueError):
    pass


def digest(x):
    return sha256(encode(x)).hexdigest()


class Receipts:
    def __init__(self,path):
        self.db=sqlite3.connect(path,isolation_level=None,timeout=2)
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS decision(
            realm TEXT NOT NULL, generation INTEGER NOT NULL, body_hash TEXT NOT NULL,
            PRIMARY KEY(realm,generation)
          );
          CREATE TABLE IF NOT EXISTS presented(
            realm TEXT NOT NULL, generation INTEGER NOT NULL, reader TEXT NOT NULL,
            receipt_hash TEXT NOT NULL, PRIMARY KEY(realm,generation,reader)
          );
        """)

    def close(self):
        self.db.close()

    @contextmanager
    def write(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        else:
            self.db.execute("COMMIT")

    def put(self,realm,generation,decision):
        if not realm or type(generation) is not int or generation<1:
            raise ValueError("invalid generation")
        binding=digest(decision)
        with self.write():
            last=self.db.execute("SELECT max(generation) FROM decision WHERE realm=?",(realm,)).fetchone()[0]
            if last is not None and last>=generation:
                raise Stale("already recorded or superseded generation")
            self.db.execute("INSERT INTO decision VALUES (?,?,?)",(realm,generation,binding))
        return binding

    def acknowledge(self,realm,generation,decision,reader,*,authorized,live,observed):
        # Intentionally read from an explicit independent reader. This does not
        # grant access or claim comprehension; caller must authenticate that reader.
        if not reader:
            raise ValueError("missing reader")
        view=project(decision,authorized,live)
        if not view or encode(view)!=encode(observed):
            raise Stale("observed projection does not match authorized current evidence")
        with self.write():
            current=self.db.execute("SELECT generation,body_hash FROM decision WHERE realm=? "
                    "ORDER BY generation DESC LIMIT 1",(realm,)).fetchone()
            if current!=(generation,digest(decision)):
                raise Stale("decision changed or superseded")
            receipt=digest([realm,generation,reader,view])
            old=self.db.execute("SELECT receipt_hash FROM presented WHERE realm=? AND generation=? AND reader=?",
                                (realm,generation,reader)).fetchone()
            if old:
                if old!=(receipt,):
                    raise Stale("conflicting observed content")
                return receipt,False
            self.db.execute("INSERT INTO presented VALUES (?,?,?,?)",(realm,generation,reader,receipt))
        return receipt,True

    def readers(self,realm,generation):
        return tuple(x[0] for x in self.db.execute("SELECT reader FROM presented WHERE realm=? "
                       "AND generation=? ORDER BY reader",(realm,generation)))
