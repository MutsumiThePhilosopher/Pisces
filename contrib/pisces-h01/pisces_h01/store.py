"""Disposable SQLite views. One writer, bounded incremental reads and transactional cursors."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import hashlib
import os
from pathlib import Path
import sqlite3
import time

from . import ALGORITHM
from . import events
from .adapter import line, plain_file
from .codec import (Fault, Rejected, canonical, hashed, native_time, require, uid)
from .config import private, write_private


SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (k TEXT PRIMARY KEY, v TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cursor (
  singleton INTEGER PRIMARY KEY CHECK(singleton=1), offset INTEGER, n INTEGER,
  last_start INTEGER, digest TEXT, dev TEXT, ino TEXT);
INSERT OR IGNORE INTO cursor VALUES(1,0,0,0,'','','');
CREATE TABLE IF NOT EXISTS steps (
  id TEXT PRIMARY KEY, branch TEXT, kind TEXT, ts INTEGER, start INTEGER, stop INTEGER,
  digest TEXT, content_hash TEXT, visible INTEGER, seq INTEGER, run TEXT);
CREATE INDEX IF NOT EXISTS native_kind ON steps(kind,seq);
CREATE INDEX IF NOT EXISTS native_run ON steps(run,seq);
CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY, kind TEXT, branch TEXT, mode TEXT, occurred INTEGER,
  observed INTEGER, producer TEXT, refs TEXT, config TEXT, seq INTEGER);
CREATE INDEX IF NOT EXISTS event_kind ON events(kind,seq);
CREATE TABLE IF NOT EXISTS faults (seq INTEGER PRIMARY KEY, code TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS waiting (
  id TEXT, parent TEXT, PRIMARY KEY(id,parent));
CREATE INDEX IF NOT EXISTS awaits ON waiting(parent);
CREATE TABLE IF NOT EXISTS ready (id TEXT PRIMARY KEY, seq INTEGER);
CREATE TABLE IF NOT EXISTS requests (
  id TEXT PRIMARY KEY, seq INTEGER, receipt TEXT UNIQUE, status TEXT);
CREATE TABLE IF NOT EXISTS effects (
  id TEXT PRIMARY KEY, origin TEXT, spec TEXT, hash TEXT, published INTEGER);
CREATE INDEX IF NOT EXISTS unpublished ON effects(published);
CREATE TABLE IF NOT EXISTS branches (
  id TEXT PRIMARY KEY, fork TEXT UNIQUE, mode TEXT, authorized_by TEXT, offset INTEGER);
CREATE TABLE IF NOT EXISTS merges (id TEXT PRIMARY KEY, child TEXT, last_step TEXT);
CREATE VIEW IF NOT EXISTS lineage AS
  SELECT m.*, CASE WHEN b.mode IS NULL THEN 'unbound'
                   WHEN s.id IS NULL THEN 'pending'
                   ELSE b.mode END AS mode
  FROM merges m LEFT JOIN branches b ON m.child=b.id
  LEFT JOIN steps s ON m.last_step=s.id AND s.branch=b.id;
CREATE TABLE IF NOT EXISTS simulations (
  id TEXT PRIMARY KEY, branch TEXT, premises TEXT, hypothesis TEXT, seq INTEGER);
"""


def rows(db, sql, args=()):
    return [dict(row) for row in db.execute(sql, args)]


def value(db, sql, args=(), fallback=None):
    row = db.execute(sql, args).fetchone()
    return row[0] if row is not None else fallback


def connect(path, *, read_only=False, create=False):
    if path == ":memory:" and not read_only:
        db = sqlite3.connect(path)
    else:
        path = Path(path)
        if create:
            write_private(path, b"")
        private(path)
        uri = path.absolute().as_uri() + ("?mode=ro" if read_only else "?mode=rw")
        db = sqlite3.connect(uri, uri=True, timeout=1.5)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA foreign_keys=ON")
    if read_only:
        db.execute("PRAGMA query_only=ON")
    else:
        db.execute("PRAGMA synchronous=FULL")
    return db


@contextmanager
def lock(control, seconds=6):
    fd = os.open(control.directory / "writer.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        until = time.monotonic() + seconds
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= until:
                    raise Fault("writer_busy") from None
                time.sleep(0.02)
        yield
    finally:
        os.close(fd)


def state_digest(db):
    """No local inode, lock, SQLite page layout or other machine state in the digest."""
    h = hashlib.sha256()
    tables = db.execute("SELECT name FROM sqlite_schema WHERE type='table' ORDER BY name")
    for (table,) in tables:
        # Only schema identifiers obtained from a private projection.
        if not table.replace("_", "").isalnum():
            raise Fault("schema_name")
        h.update(table.encode() + b"\n")
        if table == "cursor":
            sql = "SELECT offset,n,last_start,digest FROM cursor"
        else:
            columns = len(db.execute(f'SELECT * FROM "{table}" LIMIT 0').description)
            order = ",".join(str(i + 1) for i in range(columns))
            sql = f'SELECT * FROM "{table}" ORDER BY {order}'
        for row in db.execute(sql):
            h.update(canonical(list(row)).encode() + b"\n")
    return h.hexdigest()


def stage(db, spec):
    db.execute("INSERT INTO effects VALUES(?,?,?,?,0)",
               (spec["eid"], spec["refs"][0], canonical(spec), hashed(spec)))


def _effect_received(db, body):
    eid = body["event_id"]
    row = db.execute("SELECT spec FROM effects WHERE id=? AND published=0", (eid,)).fetchone()
    if not row:
        raise Fault("unexpected_derived_event")
    expected = json.loads(row[0])
    actual = dict(kind=body["kind"][4:], producer=body["producer"], eid=eid,
                  payload=body["payload"], refs=body["causal_refs"],
                  observed_at=body["observed_at"], config_hash=body["config_hash"],
                  limits=body["limits"])
    if hashed(expected) != hashed(actual):
        raise Fault("derived_event_mismatch")
    db.execute("UPDATE effects SET spec=NULL,published=1 WHERE id=?", (eid,))


def _branch_slice(file, start, end=None, limit=128):
    file.seek(start)
    items = []
    digests = []
    while len(items) < limit and (end is None or file.tell() < end):
        entry = line(file)
        if not entry:
            break
        items.append(entry)
        digests.append(entry[3])
    return items, {"start": start, "stop": file.tell(), "proof": hashed(digests)}


class References:
    """Same visibility and branch rules for the writer and read-only views."""
    def __init__(self, adapter, db):
        self.adapter = adapter
        self.control = adapter.control
        self.db = db

    def ref(self, sid, actual=True):
        row = self.db.execute("SELECT * FROM steps WHERE id=?", (uid(sid),)).fetchone()
        require(row and row["visible"], "unavailable_ref")
        # A native step ID alone authenticates no continuity event. Only
        # the dedicated reader may promote a verified, typed observation.
        require(row["kind"] != "continuity.event", "unverified_continuity_ref")
        if actual and row["branch"] != self.control.root:
            require(value(self.db, "SELECT mode FROM branches WHERE id=?",
                          (row["branch"],)) == "actual", "imagined_ref")
        if actual and row["kind"] == "h01":
            require(value(self.db, "SELECT mode FROM events WHERE id=?", (sid,)) == "actual",
                    "imagined_ref")
        return row


class Store(References):
    def __init__(self, adapter, db, project):
        super().__init__(adapter, db)
        self.project = project
        # Refuse an older projection before attempting any schema additions.
        if value(db, "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='metadata'"):
            for k, expected in (("algorithm", ALGORITHM), ("identity", self.control.root)):
                found = value(db, "SELECT v FROM metadata WHERE k=?", (k,))
                if found is not None and found != expected:
                    raise Fault("projection_version_or_identity")
        db.executescript(SCHEMA + project.schema)
        with db:
            for k, v in (("algorithm", ALGORITHM), ("identity", self.control.root)):
                db.execute("INSERT OR IGNORE INTO metadata VALUES(?,?)", (k, v))
                if value(db, "SELECT v FROM metadata WHERE k=?", (k,)) != v:
                    raise Fault("projection_version_or_identity")

    def _visible(self, sid):
        db = self.db
        db.execute("UPDATE steps SET visible=1 WHERE id=?", (sid,))
        children = list(db.execute("SELECT id FROM waiting WHERE parent=?", (sid,)))
        db.execute("DELETE FROM waiting WHERE parent=?", (sid,))
        for (child,) in children:
            if not value(db, "SELECT 1 FROM waiting WHERE id=?", (child,)):
                db.execute("INSERT OR IGNORE INTO ready SELECT id,seq FROM steps WHERE id=?", (child,))

    def _index(self, item, seq, branch):
        row, start, stop, digest = item
        sid, kind = row["step_id"], row["type"]
        db = self.db
        root = self.control.root
        refs = []
        try:
            if kind in ("h01", "h01.request"):
                require(branch == root, "unpublished_child_request")
                if kind == "h01":
                    refs = events.verify(self.control, row)["causal_refs"]
                else:
                    refs = events.read_request(row, root)["refs"]
            elif kind == "merge" and branch == root:
                uid(row.get("from_traj"))
                uid(row.get("from_step"))
        except Rejected as e:
            if str(e) == "event_version":
                raise Fault("source_version") from None
            db.execute("INSERT OR IGNORE INTO faults VALUES(?,?)", (seq, str(e)))
            return
        fingerprint = hashed({k: v for k, v in row.items() if k != "ts"})
        old = db.execute("SELECT branch,content_hash FROM steps WHERE id=?", (sid,)).fetchone()
        if old:
            if old["content_hash"] != fingerprint or old["branch"] != branch:
                raise Fault("conflicting_step_id")
            return
        run = row.get("run_id")
        db.execute("INSERT INTO steps VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                   (sid, branch, kind, native_time(row["ts"]), start, stop, digest, fingerprint, 0, seq,
                    run if type(run) is str and len(run) <= 128 else None))
        if refs:
            for parent in refs:
                if not value(db, "SELECT visible FROM steps WHERE id=?", (parent,)):
                    db.execute("INSERT INTO waiting VALUES(?,?)", (sid, parent))
            if not value(db, "SELECT 1 FROM waiting WHERE id=?", (sid,)):
                db.execute("INSERT INTO ready VALUES(?,?)", (sid, seq))
        else:
            if kind == "merge" and branch == root:
                db.execute("INSERT INTO merges VALUES(?,?,?)",
                           (sid, row["from_traj"], row["from_step"]))
            self._visible(sid)

    def prepare_branch(self, fork, mode, limit=128):
        r = self.ref(fork)
        require(r["branch"] == self.control.root and r["kind"] == "fork", "not_fork")
        branch = uid(self.adapter.original(self.db, fork)["child"])
        old = self.db.execute("SELECT * FROM branches WHERE id=?", (branch,)).fetchone()
        require(not old or old["mode"] == mode, "mode_locked")
        path = self.adapter.child(branch, fork)
        with plain_file(path) as file:
            items, proof = _branch_slice(file, old["offset"] if old else 0, limit=limit)
        require(items, "no_new_child_steps")
        return ("branch.indexed" if old else "branch.bound",
                dict(proof, child=branch, fork=fork, mode=mode))

    def _branch(self, b, seq):
        p = b["payload"]
        db = self.db
        branch, fork = p["child"], p["fork"]
        if self.adapter.original(db, fork).get("child") != branch:
            raise Fault("fork_mismatch")
        old = db.execute("SELECT * FROM branches WHERE id=?", (branch,)).fetchone()
        if old and (old["offset"] != p["start"] or old["mode"] != p["mode"]):
            raise Fault("child_cursor")
        with plain_file(self.adapter.child(branch, fork)) as file:
            items, proof = _branch_slice(file, p["start"], p["stop"])
        if any(p[k] != proof[k] for k in proof):
            raise Fault("child_integrity")
        if old:
            db.execute("UPDATE branches SET offset=? WHERE id=?", (p["stop"], branch))
        else:
            db.execute("INSERT INTO branches VALUES(?,?,?,?,?)",
                       (branch, fork, p["mode"], b["event_id"], p["stop"]))
        for item in items:
            self._index(item, seq, branch)

    def _resolve(self, sid, seq):
        db = self.db
        row = self.adapter.original(db, sid)
        if row["type"] == "h01.request":
            db.execute("INSERT INTO requests VALUES(?,?,NULL,'pending')", (sid, seq))
            self._visible(sid)
            return
        b = events.verify(self.control, row)
        kind = b["kind"][4:]
        refs = b["causal_refs"]
        for ref in refs:
            self.ref(ref, actual=b["mode"] == "actual")
        if b["branch_id"] != self.control.root and b["mode"] == "actual":
            require(any(self.ref(ref)["branch"] == b["branch_id"] for ref in refs),
                    "no_child_anchor")
        db.execute("INSERT INTO events VALUES(?,?,?,?,?,?,?,?,?,?)",
                   (sid, kind, b["branch_id"], b["mode"], b["occurred_at"], b["observed_at"],
                    b["producer"], canonical(refs), b["config_hash"], seq))
        if kind in ("branch.bound", "branch.indexed"):
            self._branch(b, seq)
        elif kind in events.EFFECTS:
            _effect_received(db, b)
        elif kind == "counterfactual.proposed":
            db.execute("INSERT INTO simulations VALUES(?,?,?,?,?)",
                       (sid, b["branch_id"], canonical(refs), b["payload"]["hypothesis"], seq))
        elif kind != "request.refused":
            self.project.apply(self, b, seq)
        if b["producer"] == "model" or kind == "request.refused":
            result = "refused" if kind == "request.refused" else "accepted"
            changed = db.execute("UPDATE requests SET receipt=?,status=? WHERE id=? AND status='pending'",
                                 (sid, result, refs[0])).rowcount
            if changed != 1:
                raise Fault("missing_request")
        self._visible(sid)

    def consume(self, limit, checkpoint=lambda _: None):
        db = self.db
        count = 0
        with plain_file(self.adapter.path) as file, db:
            db.execute("BEGIN IMMEDIATE")
            c = dict(db.execute("SELECT * FROM cursor").fetchone())
            st = os.fstat(file.fileno())
            if c["offset"]:
                if c["dev"] != str(st.st_dev) or c["ino"] != str(st.st_ino) or st.st_size < c["offset"]:
                    raise Fault("trajectory_replaced_or_truncated")
                file.seek(c["last_start"])
                previous = line(file)
                if not previous or previous[3] != c["digest"] or file.tell() != c["offset"]:
                    raise Fault("cursor_mismatch")
            while count < limit:
                waiting = db.execute("SELECT id FROM ready ORDER BY seq,id LIMIT 1").fetchone()
                if waiting:
                    db.execute("DELETE FROM ready WHERE id=?", (waiting[0],))
                    self._resolve(waiting[0], c["n"])
                else:
                    item = line(file)
                    if not item:
                        break
                    c.update(last_start=item[1], offset=item[2], n=c["n"] + 1, digest=item[3],
                             dev=str(st.st_dev), ino=str(st.st_ino))
                    self._index(item, c["n"], self.control.root)
                count += 1
            db.execute("UPDATE cursor SET offset=:offset,n=:n,last_start=:last_start,"
                       "digest=:digest,dev=:dev,ino=:ino", c)
            if count:
                checkpoint("before_commit")
        if count:
            checkpoint("after_commit")
        return count
