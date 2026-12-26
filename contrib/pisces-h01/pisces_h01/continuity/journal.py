"""Continuity is a reduction of signed native steps, never a second mutable history.

One long-lived *ownership* lock. The independent H01 writer lock spans one
durable append at most, never a tool or provider operation. A private,
immutable attachment carries privileged state deltas; ordinary context and
arbitrary Bash can only see the reference. A detached attachment is inert.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass
import fcntl
import hashlib
import hmac
import os
import threading
import time
import uuid

from .. import meter
from ..adapter import Adapter, plain_file
from ..codec import (Fault, array, canonical, fields, hashed, millis, name,
                     number, one, parse, public_data, require, timestamp, uid, unique_ids)
from ..config import private, write_private
from ..runtime import Projection, session
from ..store import Store, connect, value
from . import DOMAINS, SCHEMA

KIND = "continuity.event"
SOURCE = "pisces-cognition"
# The raw Headlong step is still small. Large authenticated deltas stay
# inside the same digest-bound atomic attachment, never a second timeline.
MAX = meter.OUTER_FRAME
INLINE_REFS = 192
# The writer only accepts internal commands. Model work has a different, small vocabulary.
FAMILIES = {
    "runtime": "opened closed offline control clock drain stopped resumed checkpoint gap",
    "thread": "created changed waiting dormant resumed archived linked conflict",
    "workset": "committed conflict",
    "inbox": "ingested projected revised covered gap consumed",
    "workspace": "proposed selected broadcast consumed",
    "focus": "acquired yielded arbitration",
    "compute": "requested reserved started progress steer cancel terminal unknown reconciled refused quarantined",
    "input": "presented used missed",
    "session": "opened synced checkpointed invalidated retired lost",
    "migration": "prepared committed aborted degraded",
    "action": "proposed accepted rejected dispatching running cancel terminal unknown reconciled",
    "part": "reserved terminal reconciled",
    "followup": "opened running closed",
    "reply": "queued composing composed dropped delivering sent failed no_reply unknown reconciled",
    "budget": "reserved settled refused released",
}
KINDS = frozenset(prefix+"."+verb for prefix, verbs in FAMILIES.items() for verb in verbs.split())
COLLECTIONS = frozenset(("runtime grant thread workset dependency stream inbox cursor candidate "
                         "workspace focus service queue unit session migration action reply part followup access "
                         "manifest checkpoint policy").split())
BODY = ("schema", "identity", "instance", "grant", "epoch", "seq", "parent", "mode", "branch",
        "event", "kind", "occurred", "ingested", "boot", "elapsed_ms", "refs", "domains",
        "fingerprint", "attachment")
PAYLOAD = ("schema", "facts", "changes")
ATTACHMENT = "pisces.continuity.delta/1"
EXTENDED = "pisces.continuity.delta/2"


def parents(body,payload):
    if payload["schema"]==ATTACHMENT:
        fields(payload,PAYLOAD)
        return unique_ids(body["refs"],INLINE_REFS,1)
    fields(payload,(*PAYLOAD,"remaining_refs"))
    require(payload["schema"]==EXTENDED and len(body["refs"])==INLINE_REFS
            and type(payload["remaining_refs"]) is list and payload["remaining_refs"],"continuity_version")
    return unique_ids(body["refs"]+payload["remaining_refs"],meter.PROTOCOL_ROWS,1)


def uuid4():
    return str(uuid.uuid4())


def integer(n, lo=0, hi=2**53-1):
    return number(n, lo, hi, integer=True)


def digest(s):
    require(type(s) is str and len(s) == 64 and all(c in "0123456789abcdef" for c in s),
            "digest")
    return s


def seal(control, obj):
    return hmac.new(control.secret, b"pisces.continuity\0"+canonical(obj).encode(),
                    hashlib.sha256).hexdigest()


def safe(data):
    """Apply the original secret filter and forbid backend-only structures."""
    def walk(obj):
        if type(obj) is list:
            for x in obj:
                walk(x)
        if type(obj) is dict:
            for k, v in obj.items():
                require(k.casefold() not in {"reasoning_content", "rollout", "api_key",
                                               "raw_reasoning", "authorization"}, "private_protocol")
                walk(v)
    parsed = parse(canonical(data), MAX)
    walk(parsed)
    return public_data(parsed)


def attachment(control, sha, data=None):
    folder = control.directory/"continuity"
    if data is not None and not folder.exists():
        folder.mkdir(mode=0o700)
        sync(control.directory)
    path = private(folder, True)/digest(sha)
    if data is not None and not os.path.lexists(path):
        # Publish content atomically. A crash before the traj append leaves
        # unreferenced bytes only, not a second source of current state.
        tmp = folder/("writing-"+uuid4())
        write_private(tmp, data)
        os.replace(tmp, path)
        sync(folder)
    try:
        with plain_file(private(path)) as f:
            size = os.fstat(f.fileno()).st_size
            if size > MAX:
                raise Fault("attachment_digest")
            # Size the allocation from the open file. The extra byte detects
            # growth up to this read without reserving the whole frame limit.
            raw = f.read(size + 1)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha:
            raise Fault("attachment_digest")
        return fields(parse(raw, MAX), PAYLOAD, ("remaining_refs",))
    except FileNotFoundError:
        raise Fault("attachment_gap") from None


def sync(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Record:
    version: int
    ref: str
    domains: tuple
    data: dict


def change(collection, item, previous, data):
    """A caller must carry the version it read. None is create-only."""
    return dict(collection=one(collection, COLLECTIONS), id=name(item, 160),
                expected=0 if previous is None else integer(previous.version, 1), data=data)


def fingerprint(kind, refs, domains, payload):
    return hashed([kind, refs, domains, payload])


class View:
    """In-memory index over the H01 steps cursor. Historical payloads stay on disk."""

    def __init__(self, control):
        self.control = control
        self.cursor = 0
        self.instance = self.grant = None
        self.epoch = 0
        self.frontier = control.root
        self.records = {}
        self.events = {}
        self.order = []
        # Disposable coordinate-only projection of verified intent revisions.
        from .intention_history import IntentIndex
        self.intent_index = IntentIndex(control)

    def get(self, collection, item, *, required=False):
        record = self.records.get((collection, item))
        require(not required or record is not None, "unknown_record")
        return deepcopy(record)

    def items(self, collection):
        return {k: deepcopy(v) for (c, k), v in tuple(self.records.items()) if c == collection}

    def detail(self, event):
        return attachment(self.control, self.events[uid(event)]["attachment"])

    def checksum(self):
        return hashed([self.control.root, self.frontier,
                       [(c, k, v.version, v.ref, v.data) for (c, k), v in sorted(self.records.items())],
                       [hashed(self.events[x]) for x in self.order]])

    def check(self, b, payload, store, native_seq):
        fields(b, BODY)
        require(b["schema"] == SCHEMA and payload["schema"] in (ATTACHMENT,EXTENDED), "continuity_version")
        one(b["kind"], KINDS)
        opened = b["kind"] == "runtime.opened"
        require(b["identity"] == b["branch"] == self.control.root and b["mode"] == "actual",
                "continuity_identity")
        require(name(b["instance"]) == (self.instance or b["instance"])
                and (opened or (self.epoch and b["grant"] == self.grant))
                and integer(b["epoch"], 1) == self.epoch+int(opened), "owner_epoch")
        uid(b["event"])
        uid(b["grant"])
        uid(b["boot"])
        timestamp(b["occurred"])
        timestamp(b["ingested"])
        integer(b["elapsed_ms"])
        require(integer(b["seq"], 1) == len(self.order)+1 and b["parent"] == self.frontier
                and b["event"] not in self.events, "continuity_order")
        domains = {one(x, DOMAINS) for x in array(b["domains"], len(DOMAINS), 1)}
        require(sorted(domains) == b["domains"], "domains")
        for sid in parents(b,payload):
            if sid in self.events:
                require(domains.issuperset(self.events[sid]["domains"]), "lost_domain")
            else:
                parent = store.ref(sid)
                require(parent["kind"] != KIND and parent["seq"] < native_seq and
                        parent["branch"] == self.control.root, "continuity_ref")
        require(type(payload["facts"]) is dict and
                b["fingerprint"] == fingerprint(b["kind"], b["refs"], b["domains"], payload),
                "continuity_fingerprint")
        seen = set()
        for entry in array(payload["changes"], meter.PROTOCOL_ROWS):
            fields(entry, ("collection", "id", "expected", "data"))
            ident = (one(entry["collection"], COLLECTIONS), name(entry["id"], 160))
            prior = self.records.get(ident)
            require(ident not in seen and type(entry["data"]) is dict and
                    integer(entry["expected"]) == (prior.version if prior else 0), "stale_revision")
            require(not prior or domains.issuperset(prior.domains), "lost_domain")
            seen.add(ident)

    def consume(self, store):
        upto = value(store.db, "SELECT n FROM cursor")
        require(upto >= self.cursor, "cursor_reset")
        for row in store.db.execute("""SELECT id,seq FROM steps WHERE branch=? AND kind=?
                                        AND visible AND seq>? ORDER BY seq""",
                                    (self.control.root, KIND, self.cursor)):
            native = store.adapter.original(store.db, row["id"])
            fields(native, ("type", "source", "step_id", "ts", "body", "seal"))
            b = fields(native["body"], BODY)
            require(native["source"] == SOURCE and b["event"] == native["step_id"]
                    and hmac.compare_digest(digest(native["seal"]), seal(self.control, b)),
                    "continuity_seal")
            payload = attachment(self.control, b["attachment"])
            self.check(b, payload, store, row["seq"])
            if self.intent_index is not None:
                try:
                    self.intent_index.consume(b, payload, self.records)
                except Exception:
                    # The disposable accelerator has no authority to interrupt
                    # verified Journal reduction. Refuse its reads until replay.
                    self.intent_index = None
            for entry in payload["changes"]:
                self.records[entry["collection"], entry["id"]] = Record(
                    entry["expected"]+1, b["event"], tuple(b["domains"]), entry["data"])
            self.instance, self.epoch, self.grant = b["instance"], b["epoch"], b["grant"]
            self.frontier = b["event"]
            self.events[b["event"]] = b
            self.order.append(b["event"])
            self.cursor = row["seq"]
        self.cursor = upto


def replay(control):
    """Rebuild from raw steps and referenced content. Never sync live proposals."""
    with closing(connect(":memory:")) as db:
        store = Store(Adapter(control), db, Projection)
        view = View(control)
        while store.consume(256):
            view.consume(store)
        view.consume(store)
        return view


class Journal(View):
    def __init__(self, control, *, clock=millis, monotonic=time.monotonic, fault=lambda _: None):
        super().__init__(control)
        self.clock, self.monotonic, self.fault = clock, monotonic, fault
        self.boot = uuid4()
        self.zero = monotonic()
        self._mutex = threading.RLock()
        self._owner = None
        self._domain = "unknown"

    def refresh(self):
        with self._mutex, session(self.control, now=self.clock) as r:
            r.drain()
            self.consume(r.store)

    @contextmanager
    def owner(self, instance, grant, *, domain="private", policy=None):
        """Only trusted launchers bind this. An owner epoch does not authorize any calls."""
        require(self._owner is None and self.control.cfg["identity_scope"] in
                ("single_user", "informed_test"), "owner")
        ownerfile = self.control.directory/"view"/"continuity.owner"
        fd = os.open(ownerfile, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            private(ownerfile)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise Fault("owner_busy") from None
            self.refresh()
            self._domain = one(domain, DOMAINS)
            self._owner = (name(instance), uid(grant), self.epoch+1)
            previous_at = self.events[self.frontier]["ingested"] if self.order else None
            self._write("runtime.opened", (), (), {"policy": policy or {}, "prior_at": previous_at,
                        "clock_backwards": previous_at is not None and self.clock() < previous_at},
                        None, None, (), opening=True)
            yield self
        finally:
            self._owner = None
            os.close(fd)

    def emit(self, kind, changes=(), refs=(), facts=None, *, event=None, occurred=None, domains=()):
        require(kind != "runtime.opened", "owner")
        return self._write(kind, changes, refs, facts or {}, event, occurred, domains)

    def _write(self, kind, changes, refs, facts, event, occurred, domains, *, opening=False):
        with self._mutex, session(self.control, now=self.clock) as r:
            require(self._owner, "no_owner")
            r.drain()
            self.consume(r.store)
            instance, grant, epoch = self._owner
            require(self.epoch + int(opening) == epoch and
                    (opening or (instance, grant) == (self.instance, self.grant)), "lost_owner")
            labels = {self._domain, *domains}
            refs = list(dict.fromkeys(refs)) or [self.control.root]
            delta=dict(schema=ATTACHMENT,facts=facts,changes=list(changes))
            if len(refs)>INLINE_REFS:
                delta.update(schema=EXTENDED,remaining_refs=refs[INLINE_REFS:])
            payload=safe(delta)
            for sid in refs:
                if sid in self.events:
                    labels.update(self.events[sid]["domains"])
                elif sid != self.control.root:
                    # A private history cannot be re-tagged by a caller on a single event.
                    labels.add(self._domain)
            refs=refs[:INLINE_REFS]
            identifier = uid(event) if event is not None else uuid4()
            existing = self.events.get(identifier)
            if existing:
                # Reconcile against the original labels, not the labels of newer versions.
                require(set(existing["domains"]).issuperset(labels) and existing["fingerprint"] ==
                        fingerprint(kind, refs, existing["domains"], payload), "event_reused")
                return identifier
            for x in payload["changes"]:
                if x["collection"] in ("thread","workset"):
                    frozen = self.get("migration",x["id"])
                    require(not frozen or frozen.data["state"]!="prepared","migration_frozen")
                old = self.records.get((x["collection"], x["id"]))
                if old:
                    labels.update(old.domains)
            labels = sorted(labels)
            now = self.clock()
            data = canonical(payload).encode()
            b = dict(schema=SCHEMA, identity=self.control.root, instance=instance,
                     epoch=epoch, seq=len(self.order)+1, grant=grant, branch=self.control.root,
                     mode="actual", kind=kind, event=identifier, parent=self.frontier, boot=self.boot,
                     elapsed_ms=int((self.monotonic()-self.zero)*1000), refs=refs, domains=labels,
                     occurred=now if occurred is None else occurred, ingested=now,
                     fingerprint=fingerprint(kind, refs, labels, payload), attachment=hashed(payload))
            self.check(public_data(b), payload, r.store, self.cursor+1)
            for entry in payload["changes"]:
                if entry["collection"] == "thread":
                    from .threads import check_thread_write
                    tid = entry["id"]
                    check_thread_write(self, kind, tid, self.get("thread", tid), entry["data"])
            attachment(self.control, b["attachment"], data)
            self.fault("before_append")
            r._publish(dict(type=KIND, source=SOURCE, step_id=identifier, body=b,
                            seal=seal(self.control, b)))
            self.fault("after_append")
            r.drain()
            self.fault("after_projection")
            self.consume(r.store)
            require(self.frontier == identifier, "missing_continuity_receipt")
            return identifier
