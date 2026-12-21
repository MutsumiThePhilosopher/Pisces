"""Offline journal for one common decision and independent, exact presentation receipts."""

from contextlib import contextmanager
from hashlib import sha256
import sqlite3
import json

from shadow import candidate_version, encode, has_material, project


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
          CREATE TABLE IF NOT EXISTS served(
            realm TEXT NOT NULL, generation INTEGER NOT NULL, reader TEXT NOT NULL,
            lanes TEXT NOT NULL, PRIMARY KEY(realm,generation,reader)
          );
          CREATE TABLE IF NOT EXISTS candidate_served(
            realm TEXT NOT NULL, generation INTEGER NOT NULL, reader TEXT NOT NULL,
            units TEXT NOT NULL, PRIMARY KEY(realm,generation,reader)
          );
          CREATE TABLE IF NOT EXISTS candidate_fairness(
            realm TEXT NOT NULL, generation INTEGER NOT NULL, snapshot TEXT NOT NULL,
            PRIMARY KEY(realm,generation)
          );
          CREATE TABLE IF NOT EXISTS fairness(
            realm TEXT NOT NULL, generation INTEGER NOT NULL, snapshot TEXT NOT NULL,
            PRIMARY KEY(realm,generation)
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
            if last is not None and self.db.execute(
                    "SELECT 1 FROM served WHERE realm=? AND generation=? AND NOT EXISTS "
                    "(SELECT 1 FROM fairness WHERE realm=? AND generation=?) LIMIT 1",
                    (realm,last,realm,last)).fetchone():
                raise Stale("settle the recorded presentation before advancing")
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
            if self.db.execute("SELECT 1 FROM fairness WHERE realm=? AND generation=?",
                               (realm,generation)).fetchone():
                raise Stale("opportunity already closed")
            served=sorted({(tuple(g["scope"]),g["lane"]) for g in view if not g["parent"]})
            self.db.execute("INSERT INTO presented VALUES (?,?,?,?)",(realm,generation,reader,receipt))
            self.db.execute("INSERT INTO served VALUES (?,?,?,?)",
                            (realm,generation,reader,encode(served).decode()))
            candidates={(tuple(scope),token) for scope,token in decision.get("candidate_eligible",())}
            presented=sorted({(tuple(g["scope"]),candidate_version(g["scope"],g["lane"],g["roots"]))
                              for g in view if not g["parent"] and g["lane"]=="recall"} & candidates)
            candidate_scopes=sorted({tuple(g["scope"]) for g in view if not g["parent"]
                    and all(has_material(c.get("body")) for c in g["cards"])})
            self.db.execute("INSERT INTO candidate_served VALUES (?,?,?,?)",
                            (realm,generation,reader,
                             encode(dict(scopes=candidate_scopes,confirmed=presented)).decode()))
        return receipt,True

    @staticmethod
    def _decode(snapshot):
        return {(tuple(scope),lane):age for scope,lane,age in json.loads(snapshot)}

    def debt(self,realm):
        last=self.db.execute("SELECT snapshot FROM fairness WHERE realm=? ORDER BY generation DESC LIMIT 1",
                             (realm,)).fetchone()
        return self._decode(last[0]) if last else {}

    def candidate_debt(self,realm):
        last=self.db.execute("SELECT snapshot FROM candidate_fairness WHERE realm=? "
                             "ORDER BY generation DESC LIMIT 1",(realm,)).fetchone()
        return self._decode(last[0]) if last else {}

    def settle(self,realm,generation,decision):
        """Close one opportunity once using only the receipt-confirmed scope and lanes."""
        with self.write():
            current=self.db.execute("SELECT generation,body_hash FROM decision WHERE realm=? "
                                    "ORDER BY generation DESC LIMIT 1",(realm,)).fetchone()
            if current!=(generation,digest(decision)):
                raise Stale("cannot settle stale decision")
            closed=self.db.execute("SELECT snapshot FROM fairness WHERE realm=? AND generation=?",
                                   (realm,generation)).fetchone()
            if closed:
                return self._decode(closed[0])
            rows=self.db.execute("SELECT lanes FROM served WHERE realm=? AND generation=?",
                                 (realm,generation)).fetchall()
            debt=self.debt(realm)
            if rows:
                served={(tuple(scope),lane) for row, in rows for scope,lane in json.loads(row)}
                eligible={(tuple(scope),lane) for scope,lane in decision["eligible"]}
                # Private presentation cannot age a lane in an unrelated audience.
                scopes={scope for scope,_ in served}
                debt={k: (0 if k in served else min(32,debt.get(k,0)+1))
                      if k[0] in scopes else debt.get(k,0) for k in eligible}
            candidates=self.candidate_debt(realm)
            if rows and "candidate_eligible" in decision:
                read=self.db.execute("SELECT units FROM candidate_served WHERE realm=? AND generation=?",
                                     (realm,generation)).fetchall()
                projections=[json.loads(row) for row, in read]
                confirmed={(tuple(scope),token) for p in projections for scope,token in p["confirmed"]}
                scopes={tuple(scope) for p in projections for scope in p["scopes"]}
                eligible_candidates={(tuple(scope),token) for scope,token
                                     in decision.get("candidate_eligible",())}
                # Other audiences are not observations about this scope.
                # In an acknowledged scope, absent/revised units lose debt.
                candidates={k:v for k,v in candidates.items() if k[0] not in scopes}
                old=self.candidate_debt(realm)
                candidates.update({k:0 if k in confirmed else min(32,old.get(k,0)+1)
                                   for k in eligible_candidates if k[0] in scopes})
            candidate_snapshot=encode(sorted((scope,token,n) for (scope,token),n in candidates.items()))
            self.db.execute("INSERT INTO candidate_fairness VALUES (?,?,?)",
                            (realm,generation,candidate_snapshot.decode()))
            snapshot=encode(sorted((scope,lane,n) for (scope,lane),n in debt.items())).decode()
            self.db.execute("INSERT INTO fairness VALUES (?,?,?)",(realm,generation,snapshot))
            return debt

    def readers(self,realm,generation):
        return tuple(x[0] for x in self.db.execute("SELECT reader FROM presented WHERE realm=? "
                       "AND generation=? ORDER BY reader",(realm,generation)))
