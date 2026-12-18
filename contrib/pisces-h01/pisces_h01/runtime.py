"""Safe-boundary orchestration and crash recovery. Replay cannot enter the publisher."""
from __future__ import annotations

from contextlib import contextmanager, closing
import json
from pathlib import Path
import sqlite3

from . import events
from .adapter import Adapter
from .codec import (Fault, Rejected, canonical, fields, hashed, key, millis, name,
                    number, one, public_data, require, text, timestamp, uid)
from .store import Store, connect, lock, state_digest, value


class Projection:
    schema = """
    CREATE TABLE IF NOT EXISTS observations (
      id TEXT PRIMARY KEY, matcher TEXT, object TEXT, detail TEXT, covered INTEGER,
      occurred INTEGER, observed INTEGER, seq INTEGER, branch TEXT);
    CREATE INDEX IF NOT EXISTS observation_target ON observations(matcher,object,occurred);
    """

    @staticmethod
    def apply(store, b, seq):
        if b["kind"] == "h01.observation.recorded":
            p = b["payload"]
            store.db.execute("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?)",
                             (b["event_id"], p["matcher"], p["object"], canonical(p["detail"]),
                              p["covered"], b["occurred_at"], b["observed_at"], seq, b["branch_id"]))
        else:
            raise Fault("unknown_event")


def proposal(op, data):
    """Syntactic checks are repeated by the trusted runtime, independent of the client."""
    require(type(data) is dict, "object")
    if op == "imagine":
        fields(data, ["hypothesis"], ["branch"])
        text(data["hypothesis"])
        if "branch" in data:
            uid(data["branch"])
    else:
        raise Rejected("operation")
    return public_data(data)


def describe(db):
    c = db.execute("SELECT n,offset FROM cursor").fetchone()
    return dict(cursor=c["n"], offset=c["offset"],
                events=value(db, "SELECT count(*) FROM events"),
                faults=value(db, "SELECT count(*) FROM faults"),
                waiting=value(db, "SELECT count(DISTINCT id) FROM waiting"),
                ready=value(db, "SELECT count(*) FROM ready"),
                pending=value(db, "SELECT count(*) FROM requests WHERE status='pending'"),
                unpublished=value(db, "SELECT count(*) FROM effects WHERE published=0"))


def replay(control, destination=":memory:"):
    """Read only the authorized log and child slices. No code, I/O probes, clocks or publication."""
    if destination != ":memory:":
        destination = Path(destination).absolute()
        require(destination.parent.resolve() == control.directory and destination != control.view,
                "destination")
    with closing(connect(destination, create=True)) as db:
        store = Store(Adapter(control), db, Projection)
        while store.consume(512):
            pass
        return dict(describe(db), digest=state_digest(db))


@contextmanager
def session(control, *, now=millis, checkpoint=lambda _: None, timeout=6):
    require(control.cfg["h01_enabled"], "disabled")
    with lock(control, timeout):
        with closing(connect(control.view, create=not control.view.exists())) as db:
            store = Store(Adapter(control), db, Projection)
            yield Runtime(store, now, checkpoint)


class Runtime:
    def __init__(self, store, now, checkpoint):
        self.store = store
        self.db = store.db
        self.control = store.control
        self.cfg = self.control.cfg
        self.now = now
        self.checkpoint = checkpoint

    def _publish(self, row):
        self.checkpoint("before_append")
        result = self.store.adapter.publish(row)
        self.checkpoint("after_append")
        return result

    def _approve(self, request_id):
        row = self.store.adapter.original(self.db, request_id)
        req = events.read_request(row, self.control.root)
        op, data = req["op"], req["data"]
        refs = [request_id, *req["refs"]]
        eid = events.event_id(self.control.root, "receipt", request_id)
        now = self.now()
        options = {}
        try:
            proposal(op, data)
            for ref in req["refs"]:
                self.store.ref(ref, actual=op != "imagine")
            if op == "imagine":
                branch = data.get("branch", key(request_id, "simulation"))
                if "branch" in data:
                    require(value(self.db, "SELECT mode FROM branches WHERE id=?", (branch,))
                            == "simulation", "not_simulation")
                options = {"branch": branch, "simulation": True}
            description = dict(op=op, **data)
            return events.make(self.control, events.PROPOSALS[op], "model", description,
                               refs, now, eid=eid, **options)
        except Rejected as e:
            return events.make(self.control, "request.refused", "operator",
                               {"reason": str(e)}, [request_id], now, eid=eid)

    def sync(self, limit=None):
        """Read before republishing after a restart. Never issue actions on a replay."""
        remaining = self.cfg["work_items_per_cycle"] if limit is None else limit
        while remaining > 0:
            consumed = self.store.consume(remaining, self.checkpoint)
            remaining -= consumed
            if remaining <= 0:
                break
            pending = value(self.db, "SELECT spec FROM effects WHERE published=0 ORDER BY rowid LIMIT 1")
            if pending:
                row = events.make(self.control, **json.loads(pending))
            else:
                req = value(self.db, "SELECT id FROM requests WHERE status='pending' ORDER BY seq LIMIT 1")
                if not req:
                    return True
                row = self._approve(req)
            self._publish(row)
            remaining -= 1
        return False

    def drain(self):
        for _ in range(512):
            if self.sync(1024):
                return
        raise Fault("backlog_limit")

    def record(self, kind, producer, payload, refs=(), **options):
        """Trusted callers supply normalized payloads. CLI has no generic record method."""
        if not self.sync():
            raise Fault("backlog")
        refs = list(refs) or [self.control.root]
        for ref in refs:
            self.store.ref(ref)
        branch = options.get("branch", self.control.root)
        if branch != self.control.root:
            require(any(self.store.ref(r)["branch"] == branch for r in refs), "child_anchor")
        row = events.make(self.control, kind, producer, payload, refs, self.now(), **options)
        eid = self._publish(row)
        if not self.sync():
            raise Fault("published_backlog")
        if not value(self.db, "SELECT 1 FROM events WHERE id=?", (eid,)):
            raise Fault("missing_receipt")
        return eid

    def propose(self, op, data, refs=(), request_id=None):
        proposal(op, data)
        if not self.sync():
            raise Fault("backlog")
        for ref in refs:
            self.store.ref(ref, actual=op != "imagine")
        req = events.request(op, data, self.control.root, list(refs) or [self.control.root], request_id)
        existing = self.db.execute("SELECT * FROM requests WHERE id=?", (req["step_id"],)).fetchone()
        if existing:
            prev = events.read_request(self.store.adapter.original(self.db, req["step_id"]),
                                       self.control.root)
            require(hashed(prev) == hashed(req), "request_key_reused")
        else:
            self._publish(req)
        if not self.sync():
            raise Fault("proposal_backlog")
        result = self.db.execute("SELECT * FROM requests WHERE id=?", (req["step_id"],)).fetchone()
        if not result or not result["receipt"]:
            raise Fault("proposal_unresolved")
        if result["status"] == "refused":
            raise Rejected(self.store.adapter.original(self.db, result["receipt"])["payload"]["reason"])
        return result["receipt"]

    def bind(self, fork, mode):
        one(mode, ("actual", "simulation"))
        if not self.sync():
            raise Fault("backlog")
        kind, payload = self.store.prepare_branch(fork, mode)
        return self.record(kind, "operator", payload, [fork])

    def signal(self, topic, obj, outcome, refs=(), *, occurred_at=None, branch=None):
        detail = dict(topic=name(topic), value=name(outcome))
        return self.record("observation.recorded", "observer",
                           dict(matcher="event/v1", object=name(obj), detail=detail, covered=True),
                           refs, occurred_at=occurred_at, branch=branch or self.control.root)
