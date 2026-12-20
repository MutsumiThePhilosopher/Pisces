"""Explicit work products. A provider return never retires a thread."""
from __future__ import annotations

from .. import meter
from ..codec import (Rejected, array, canonical, fields, hashed, name, one,
                     public_data, require, timestamp, uid, unique_ids)
from .journal import change, integer, safe, uuid4

STATES = ("runnable", "waiting", "dormant", "archived")
LISTS = ("open", "arguments", "exceptions", "questions", "hypotheses", "discarded",
         "attempts", "predictions", "counterfactuals", "links", "continuations")
SCALARS = ("page", "note", "draft", "position")
OPTIONAL = ("goal", "next_action")
CONTENT = LISTS + SCALARS
MATERIAL_LIMIT = meter.FIELD // 2
THREAD = "pisces.cognitive_thread.v2"
WORK = "pisces.working_set.v1"


def prose(s, size=2048):
    require(type(s) is str and len(s.encode()) <= size and s.strip() and
            all(ch.isprintable() or ch in "\n\t" for ch in s), "prose")
    return public_data(s)


def validate_delta(p):
    """A closed proposal. Ownership, evidence authority and resources are not fields."""
    fields(p, (), CONTENT + OPTIONAL + ("topic", "status", "reason", "evidence", "entities"))
    require(p, "empty_proposal")
    for k in p.keys() & set(LISTS):
        for v in array(p[k],meter.PROTOCOL_ROWS):
            prose(v,MATERIAL_LIMIT)
    for k in p.keys() & set(SCALARS):
        prose(p[k],MATERIAL_LIMIT)
    for k in p.keys() & set(OPTIONAL):
        if p[k] is not None:
            prose(p[k],meter.OUTPUT_FRAME)
    if "topic" in p:
        prose(p["topic"], 32768)
    if "entities" in p:
        for entity in array(p["entities"], 16):
            name(entity)
    if "evidence" in p:
        unique_ids(p["evidence"], 32)
    if "status" in p:
        one(p["status"], ("runnable", "archived", "dormant"))
        if p["status"] != "runnable":
            require("reason" in p, "missing_reason")
    if "reason" in p:
        prose(p["reason"], 512)
    require(len(canonical(p).encode())<=MATERIAL_LIMIT,"workset_full")
    return safe(p)


def validate_work(data):
    fields(data, ("schema", "revision", "coverage", "unavailable", "material", "origins",
                  "receipts", "versions", "artifacts"))
    require(data["schema"] == WORK, "workset_version")
    integer(data["revision"], 1)
    fields(data["material"], (), CONTENT)
    if data["material"]:
        validate_delta(data["material"])
    require(len(canonical(data).encode()) <= MATERIAL_LIMIT, "workset_full")
    return data


def note_source(work):
    """Notes from older revisions have unknown provenance. Keep them intact."""
    if "note" not in work["material"]:
        return None
    latest = work["artifacts"][-1] if work["artifacts"] else {}
    return latest.get("note_source", "earlier")


class Threads:
    def __init__(self, journal):
        self.j = journal

    def get(self, tid):
        t = self.j.get("thread", uid(tid), required=True)
        w = self.j.get("workset", tid, required=True)
        require(t.data["schema"] == THREAD and t.data["id"] == tid and
                t.version == t.data["revision"] and t.data["workset"] == w.ref,
                "thread_version")
        one(t.data["state"], STATES)
        validate_work(w.data)
        return t, w

    def open(self, topic=None, *, delta=None, refs=(), parents=(), domains=(), tid=None):
        tid = uid(tid) if tid is not None else uuid4()
        lineage = [self.get(p) for p in unique_ids(list(parents), 8)]
        require(not self.j.get("thread", tid), "duplicate_thread")
        p = dict(delta or {})
        if topic is not None:
            p["topic"] = topic
        if p:
            validate_delta(p)
        require("status" not in p, "open_state")
        refs = list(dict.fromkeys([*refs, *p.get("evidence", []), *(t.ref for t, _ in lineage)]))
        event = uuid4()
        thread = dict(schema=THREAD, id=tid, revision=1, state="runnable", created=event,
                      topic=p.get("topic"), goal=p.get("goal"), next_action=p.get("next_action"),
                      lineage=list(parents), entities=p.get("entities", []), waiting=[],
                      related=[], workset=event, last_semantic=None, reason=None,
                      eligible_at=None)
        work = dict(schema=WORK, revision=1, coverage=refs, unavailable=[],
                    material={k: p[k] for k in CONTENT if k in p}, origins=refs, receipts=[],
                    versions={}, artifacts=[])
        validate_work(work)
        self.j.emit("thread.created", [change("thread", tid, None, thread),
                                      change("workset", tid, None, work)], refs,
                    dict(thread=tid), event=event, domains=domains)
        return tid

    def revise(self, tid, expected, delta, *, refs=(), unit=None, receipts=(), versions=None,
               handoff=False):
        """A partial material update; retain earlier versions and distinguish inference from result."""
        with self.j._mutex:
            return self._revise(tid, expected, delta, refs, unit, receipts, versions, handoff)

    def _revise(self, tid, expected, delta, refs, unit, receipts, versions, handoff):
        p = validate_delta(delta)
        t, w = self.get(tid)
        if t.version != integer(expected, 1):
            self.j.emit("workset.conflict", refs=[t.ref, *refs],
                        facts=dict(thread=tid, expected=expected, actual=t.version, proposal=hashed(p)))
            raise Rejected("stale_revision")
        require(t.data["state"] != "archived" and not t.data["waiting"], "thread_held")
        migration = self.j.get("migration", tid)
        require(not migration or migration.data["state"] != "prepared", "migration_frozen")
        if unit:
            u = self.j.get("unit", uid(unit), required=True)
            from .sessions import session_key
            binding=self.j.get("session",session_key(tid,u.data["role"]),required=True)
            require(u.data["thread"] == tid and u.data["revision"] == expected
                    and u.data["state"] == "completed" and not u.data["manifest"].get("read_test")
                    and u.data["epoch"]==self.j.epoch and u.data["grant"]==self.j.grant
                    and u.data["session"]==binding.data["id"] and binding.data["status"] in ("cold","warm")
                    and u.data["generation"]==binding.data["generation"], "semantic_source")
            refs = [*refs, u.ref]
        for rid in receipts:
            event = self.j.events[uid(rid)]
            require(event["kind"] in ("action.terminal", "action.reconciled"), "not_receipt")
        source = note_source(w.data)
        if handoff:
            require(unit and receipts and set(p)=={"note"}, "handoff_scope")
            # shellm persists FINAL independently. An incidental pause must
            # not replace a deliberately kept note, including legacy material.
            if source in ("kept", "earlier"):
                return w.ref
            source = "previous_final"
        elif "note" in p:
            source = "kept"
        causes = list(dict.fromkeys([t.ref, w.ref, *refs, *p.get("evidence", []), *receipts]))
        event = uuid4()
        thread = {**t.data, **{k: p[k] for k in (*OPTIONAL, "topic", "entities") if k in p},
                  "revision": expected+1, "workset": event,
                  "state": p.get("status", t.data["state"]), "reason": p.get("reason")}
        if unit:
            thread["last_semantic"] = event
        materials = {**w.data["material"], **{k: p[k] for k in CONTENT if k in p}}
        # Bounded working index; the previous page is always reachable through w.ref.
        coverage = list(dict.fromkeys([*w.data["coverage"], *causes]))
        history = list(dict.fromkeys([*w.data["receipts"], *receipts]))
        artifacts = [*w.data["artifacts"], dict(id=event, unit=unit, status="provisional",
                     content_hash=hashed(p), evidence=p.get("evidence", []))]
        if source:
            artifacts[-1]["note_source"] = source
        lost = []
        for key_, values, cap in (("coverage", coverage, 64), ("receipts", history, 24),
                                  ("artifacts", artifacts, 16)):
            if len(values) > cap:
                lost.append(dict(section=key_, earlier=w.ref, omitted=len(values)-cap))
        work = validate_work(dict(w.data, revision=w.version+1, material=materials,
                                  versions={**w.data["versions"], **(versions or {})},
                                  receipts=history[-24:], coverage=coverage[-64:],
                                  artifacts=artifacts[-16:], unavailable=lost))
        self.j.emit("workset.committed", [change("thread", tid, t, thread),
                                          change("workset", tid, w, work)], causes,
                    dict(thread=tid, unit=unit, changed=sorted(p), previous=w.ref),
                    event=event)
        return event

    def transition(self, tid, revision, status, reason, *, jobs=(), refs=(), eligible=None):
        t, _ = self.get(tid)
        one(status, STATES)
        require(t.version == revision and t.data["state"] != "archived", "stale_revision")
        jobs = unique_ids(list(jobs), 16)
        require(bool(jobs) == (status == "waiting"), "waiting_conditions")
        for job in jobs:
            a = self.j.get("action", job, required=True)
            require(a.data["thread"] == tid and a.data["state"] in
                    ("accepted", "dispatching", "running", "cancel_requested"), "job_owner")
        if t.data["waiting"] and status != "waiting":
            for job in t.data["waiting"]:
                a = self.j.get("action", job, required=True)
                require(a.data["state"] in ("finished", "cancelled", "failed"), "waiting_receipt")
        if eligible is not None:
            timestamp(eligible)
        data = dict(t.data, state=status, waiting=jobs, reason=prose(reason, 512),
                    revision=t.version+1, eligible_at=eligible)
        return self.j.emit("thread."+("resumed" if status == "runnable" else status),
                           [change("thread", tid, t, data)], [t.ref, *refs], dict(thread=tid))

    def link(self, tid, revision, related, *, refs=()):
        t, _ = self.get(tid)
        other, _ = self.get(related)
        require(tid != related and t.version == revision and t.data["state"] != "archived",
                "thread_link")
        links = list(dict.fromkeys([*t.data["related"], related]))
        require(len(links) <= 32, "link_limit")
        return self.j.emit("thread.linked", [change("thread", tid, t, dict(t.data,
                            revision=t.version+1, related=links))], [t.ref, other.ref, *refs])

    def portable(self, tid, *, abbreviated=False):
        t, w = self.get(tid)
        work = w.data if not abbreviated else dict(page=w.data["material"].get("page"),
                                                    missing="summary_only")
        view = dict(thread=tid, revision=t.version, topic=t.data["topic"], goal=t.data["goal"],
                    next_action=t.data["next_action"], workset=work,
                    work_ref=w.ref, thread_ref=t.ref, waiting=t.data["waiting"],
                    domains=sorted(set(t.domains+w.domains)))
        if not abbreviated and note_source(w.data):
            view["note_source"] = note_source(w.data)
        return view
