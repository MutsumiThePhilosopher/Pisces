"""Safe-boundary orchestration and crash recovery. Replay cannot enter the publisher."""
from __future__ import annotations

from contextlib import contextmanager, closing
import json
from pathlib import Path

from . import ALGORITHM, attention, belief, events, experience, issues, logic, predict, probes, soma, world
from .adapter import Adapter
from .codec import (Fault, Rejected, canonical, fields, hashed, key, millis, name,
                    flag, one, public_data, require, text, timestamp, uid, unique_ids)
from .store import Store, connect, lock, state_digest, value


class Projection:
    schema = """
    CREATE TABLE IF NOT EXISTS observations (
      id TEXT PRIMARY KEY, matcher TEXT, object TEXT, detail TEXT, covered INTEGER,
      occurred INTEGER, observed INTEGER, seq INTEGER, branch TEXT);
    CREATE INDEX IF NOT EXISTS observation_target ON observations(matcher,object,occurred);
    CREATE TABLE IF NOT EXISTS observed_instances (
      instance TEXT PRIMARY KEY, observation TEXT UNIQUE NOT NULL);
    """ + (world.SCHEMA + logic.SCHEMA + belief.SCHEMA + issues.SCHEMA + predict.SCHEMA
           + experience.SCHEMA + soma.SCHEMA + attention.SCHEMA)

    @staticmethod
    def apply(store, b, seq):
        db, kind = store.db, b["kind"][4:]
        changed = set()
        if kind == "observation.recorded":
            p = b["payload"]
            store.db.execute("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?)",
                             (b["event_id"], p["matcher"], p["object"], canonical(p["detail"]),
                              p["covered"], b["occurred_at"], b["observed_at"], seq, b["branch_id"]))
            if p["matcher"] == "event/v1" and "instance" in p["detail"]:
                db.execute("INSERT INTO observed_instances VALUES(?,?)",
                           (p["detail"]["instance"], b["event_id"]))
            predict.observe(db, b, seq)
            changed = world.measure(db, b, seq)
        elif kind == "library.offered":
            from .library import validate_meta
            validate_meta(b["payload"])
            require(b["branch_id"] == b["identity_id"] and b["producer"] == "operator", "library_scope")
        elif kind in ("web.requested", "web.received"):
            from .public_read import verify_event
            verify_event(store, b, kind)
        elif kind == "prediction.registered":
            predict.register(db, b, seq)
        elif kind == "prediction.cancelled":
            predict.cancel(db, b, seq)
        elif kind == "clock.advanced":
            predict.observe(db, b, seq)
        elif kind == "episode.linked":
            experience.link(db, b, seq)
        elif kind == "experience.adopted":
            experience.adopt(store, b, seq)
        elif kind == "relation.changed":
            changed = experience.relation(db, b)
        elif kind == "authority.changed":
            changed = experience.authorize(db, b)
        elif kind == "soma.sampled":
            soma.apply(db, b, seq)
        elif kind.startswith("attention."):
            attention.apply(db, b, seq)
        elif kind in ("entity.proposed", "entity.mapped", "predicate.proposed"):
            world.declarations(db, b)
        elif kind in ("belief.proposed", "evidence.changed"):
            changed = world.revise(db, b)
        elif kind == "rule.changed":
            changed = logic.change_rule(db, b)
        else:
            raise Fault("unknown_event")
        belief.maintain(db, b, seq, changed)


WORLD_OPS = {"entity", "alias", "predicate", "claim", "withdraw", "revise"}


def proposal(op, data):
    """Syntactic checks are repeated by the trusted runtime, independent of the client."""
    require(type(data) is dict, "object")
    if op in WORLD_OPS:
        world.validate(op, data)
    elif op in ("register", "cancel"):
        predict.validate(op, data)
    elif op == "episode":
        experience.validate_episode(data)
    elif op == "relation":
        experience.validate_relation(data)
    elif op == "respond":
        attention.validate(data)
    elif op == "imagine":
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
def reading(c, diagnostic=False):
    """Single committed snapshot. Safe even inside a submitter's writer fence."""
    with closing(connect(c.view, read_only=True)) as db:
        db.execute("BEGIN")
        require(value(db, "SELECT v FROM metadata WHERE k='identity'") == c.root and
                value(db, "SELECT v FROM metadata WHERE k='algorithm'") == ALGORITHM, "identity_or_version")
        if not diagnostic:
            require(c.cfg["h01_enabled"], "disabled")
            require(not experience.quarantined(db), "identity_quarantined")
        yield db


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
        self.allowance = None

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
            require(not experience.quarantined(self.db), "identity_quarantined")
            proposal(op, data)
            for ref in req["refs"]:
                self.store.ref(ref, actual=op != "imagine")
            if op in WORLD_OPS:
                world.validate(op, data, self.db)
                for aid in data.get("grounds", []):
                    refs.append(value(self.db, "SELECT revision_ref FROM beliefs WHERE atom=?", (aid,)))
                refs.extend(self._withdraw_refs(data.get("withdraw", [])))
            if op in ("register", "cancel"):
                data, basis = predict.bind(self.store, op, data, now)
                refs.extend(basis)
            if op == "relation":
                data, basis = experience.bind_relation(self.store, data)
                refs.extend(basis)
            if op == "episode":
                data, basis = experience.bind_episode(self.store, data)
                refs.extend(basis)
            if op == "respond":
                attention.validate(data, self.db)
                refs.append(data["selection"])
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
        if self.allowance is not None:
            remaining = min(remaining, self.allowance)
        while remaining > 0:
            consumed = self.store.consume(remaining, self.checkpoint)
            remaining -= consumed
            if self.allowance is not None:
                self.allowance -= consumed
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
            if self.allowance is not None:
                self.allowance -= 1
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
        require(not experience.quarantined(self.db), "identity_quarantined")
        for ref in refs:
            self.store.ref(ref, actual=op != "imagine")
        req = events.request(op, data, self.control.root, list(refs) or [self.control.root], request_id)
        existing = self.db.execute("SELECT * FROM requests WHERE id=?", (req["step_id"],)).fetchone()
        if existing:
            prev = events.read_request(self.store.adapter.original(self.db, req["step_id"]),
                                       self.control.root)
            require(hashed(prev) == hashed(req), "request_key_reused")
        else:
            require(not value(self.db, "SELECT 1 FROM steps WHERE id=?", (req["step_id"],))
                    and req["step_id"] not in req["refs"], "request_key_reused")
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

    def _withdraw_refs(self, ids, owner=None):
        refs = []
        for eid in unique_ids(ids, 16):
            e = self.db.execute("SELECT * FROM evidence WHERE id=? AND active", (eid,)).fetchone()
            require(e and (not owner or e["owner"] == owner), "inactive_or_protected")
            refs.append(e["created_ref"])
        return refs

    def report(self, prop, ref, source_id, reason, *, polarity=True,
               source_class="external_report", withdraw=()):
        self.drain()
        p = {"prop": world.atom(prop, self.db), "polarity": flag(polarity),
             "source_id": name(source_id), "reason": text(reason, 320),
             "class": one(source_class, ("external_report", "document_claim")),
             "withdraw": list(withdraw)}
        return self.record("evidence.changed", "operator", p,
                           [uid(ref), *self._withdraw_refs(p["withdraw"], "operator")])

    def contract(self, ids, reason):
        self.drain()
        p = {"withdraw": unique_ids(ids, 16, 1), "reason": text(reason, 320)}
        return self.record("evidence.changed", "operator", p, self._withdraw_refs(ids, "operator"))

    def rule(self, p, refs=()):
        self.drain()
        logic.validate(self.db, p)
        previous = value(self.db, "SELECT created_ref FROM rules WHERE id=? AND active", (p["id"],))
        return self.record("rule.changed", "operator", p, [*refs, *([previous] if previous else [])])

    def mapping(self, p, refs=()):
        self.drain()
        world.validate_map(self.db, p)
        origins = [p["undo"]] if "undo" in p else [
            value(self.db, "SELECT created_ref FROM entities WHERE id=?", (p[k],))
            for k in ("source", "target")]
        return self.record("entity.mapped", "operator", p, [*refs, *origins])

    def attest(self, step, network, handle):
        self.drain()
        data = experience.attest(self.store, step, network, handle)
        return self.record("relation.changed", "operator", data, [step])

    def statement(self, p):
        self.drain()
        data, refs = experience.bind_relation(self.store, p, operator=True)
        return self.record("relation.changed", "operator", dict(op="statement", **data), refs)

    def authority(self, p):
        self.drain()
        previous = experience.policy(self.db, p)
        return self.record("authority.changed", "operator", p, [previous])

    def signal(self, topic, obj, outcome, refs=(), *, occurred_at=None, branch=None, instance=None):
        detail = dict(topic=name(topic), value=name(outcome))
        require(outcome != "absent", "reserved_absence")
        if instance is not None:
            self.drain()
            detail["instance"] = uid(instance)
            existing = self.db.execute("""
                SELECT id,object,detail,occurred,branch FROM observations o
                JOIN observed_instances i ON o.id=i.observation WHERE instance=?""", (instance,)).fetchone()
            if existing:
                require(existing["detail"] == canonical(detail) and existing["object"] == obj and
                        existing["branch"] == (branch or self.control.root) and
                        (occurred_at is None or existing["occurred"] == occurred_at), "instance_reused")
                return existing["id"]
        return self.record("observation.recorded", "observer",
                           dict(matcher="event/v1", object=name(obj), detail=detail, covered=True),
                           refs, occurred_at=occurred_at, branch=branch or self.control.root)

    def coverage(self, topic, obj, start, end, refs):
        require(timestamp(start) <= timestamp(end) <= self.now(), "interval")
        return self.record("observation.recorded", "observer",
                           dict(matcher="event/v1", object=name(obj), covered=True,
                                detail=dict(topic=name(topic), interval_start=start)),
                           unique_ids(list(refs), minimum=1), occurred_at=end)

    def probe(self, path, field=None, refs=(), *, adopt=False):
        if not self.sync():
            raise Fault("backlog")
        reading = probes.file(self.control, path, field)
        source = self.record("observation.recorded", "observer", reading, refs, occurred_at=self.now())
        if adopt and reading["covered"]:
            try:
                self.adopt_observation(source)
            except Rejected:
                pass  # ordinary optional adoption cannot erase accepted observation
        return source

    def adopt_observation(self, source):
        """Trusted isolated owner only. Reconcile one explicit accepted source."""
        self.drain()
        p = experience.adoption_data(self.store, source)
        eid = events.event_id(self.control.root, "experience.adopted", source)
        if value(self.db, "SELECT 1 FROM events WHERE id=?", (eid,)):
            experience._adopted_row(self.store, eid, source)
            return eid
        return self.record("experience.adopted", "operator", p, [source], eid=eid)

    def adopt_prediction_measurement(self, resolution):
        """Trusted isolated owner only; no default automatic adoption."""
        self.drain()
        p = experience.prediction_adoption_data(self.store, resolution)
        eid = events.event_id(self.control.root, "experience.adopted", resolution)
        if value(self.db, "SELECT 1 FROM events WHERE id=?", (eid,)):
            experience._prediction_adopted_row(self.store, eid, resolution)
            return eid
        return self.record("experience.adopted", "operator", p, p["source_refs"], eid=eid)

    def resource(self, metric, refs=()):
        detail = soma.resource(self, metric)
        return self.record("observation.recorded", "observer",
                           dict(matcher="resource/v1", object=metric, detail=detail,
                                covered="value" in detail), refs, occurred_at=self.now())

    def tick(self):
        if not self.sync():
            raise Fault("backlog")
        if predict.due(self.db, self.now()):
            return self.record("clock.advanced", "observer", {})
