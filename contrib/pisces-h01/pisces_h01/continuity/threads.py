"""Explicit work products. A provider return never retires a thread."""
from __future__ import annotations

from .. import meter
from ..codec import (Rejected, array, canonical, fields, hashed, name, one,
                     public_data, require, timestamp, uid, unique_ids)
from ..codec import key
from .journal import change, integer, safe, uuid4
from .scope import WITHDRAWAL_PREFIX

STATES = ("runnable", "dormant", "archived")
# Only these journal events can change lifecycle. Job, transfer, clock and
# permission blockers are derived from their own records. Old waits can exit.
THREAD_EDGES = {
    (None, "runnable"): ("thread.created",),
    ("runnable", "dormant"): ("thread.dormant", "workset.committed"),
    ("dormant", "runnable"): ("thread.resumed", "workspace.consumed"),
    ("runnable", "archived"): ("thread.archived",),
    ("dormant", "archived"): ("thread.archived",),
    ("waiting", "runnable"): ("thread.resumed",),
}
LISTS = ("open", "arguments", "exceptions", "questions", "hypotheses", "discarded",
         "attempts", "predictions", "counterfactuals", "links", "continuations")
SCALARS = ("page", "note", "draft", "position")
OPTIONAL = ("goal", "next_action")
CONTENT = LISTS + SCALARS + ('impression',)
MATERIAL_LIMIT = meter.FIELD // 2
IMPRESSION_SOURCE_BUDGET = 256
THREAD = "pisces.cognitive_thread.v2"
WORK = "pisces.working_set.v1"


def prose(s, size=2048):
    require(type(s) is str and len(s.encode()) <= size and s.strip() and
            all(ch.isprintable() or ch in "\n\t" for ch in s), "prose")
    return public_data(s)


def check_thread_write(journal, kind, tid, old, data):
    """Validate new writes under the journal lock. Replay keeps historical semantics."""
    source = old.data["state"] if old else None
    target = one(data.get("state"), STATES)
    require(data.get("id") == tid and data.get("schema") == THREAD and
            integer(data.get("revision"), 1) == (old.version + 1 if old else 1)
            and data.get("waiting") == [], "thread_version")
    if source == target:
        require(source != "archived" and kind in ("thread.linked", "workset.committed"),
                "thread_transition")
        return
    require(kind in THREAD_EDGES.get((source, target), ()), "thread_transition")
    if old:
        prose(data.get("reason"), 512)
        for job in old.data["waiting"]:
            action = journal.get("action", job, required=True).data
            require(action["thread"] == tid and action["state"] in ("finished", "cancelled", "failed")
                    and not action.get("pending") and not action.get("partial"), "waiting_receipt")


def impression(value):
    fields(value,("cue","statement","assessment","supports","challenges"))
    prose(value["cue"],256)
    prose(value["statement"],2048)
    one(value["assessment"],("tentative","contested","revised"))
    supports=unique_ids(value["supports"],16)
    challenges=unique_ids(value["challenges"],16)
    require(bool(supports) and not set(supports)&set(challenges),"impression_sources")
    require(bool(challenges)==(value["assessment"]!="tentative"),"impression_assessment")
    return value


def impression_revision(j, value, previous, authorized):
    # Raw IDs from a model do not establish that the source was presented.
    old_support=set(previous["supports"]) if previous else set()
    old_challenge=set(previous["challenges"]) if previous else set()
    support=set(value["supports"])
    challenge=set(value["challenges"])
    new=(support-old_support)|(challenge-old_challenge)
    require(new<=set(authorized),"impression_unseen")
    for ref in new:
        event=j.events.get(ref)
        require(event and event["kind"] in ("thread.created","workset.committed"),
                "impression_source")
        thread=j.detail(ref)["facts"]["thread"]
        # Paired conversational follow-ups can be invalidated by edits or
        # deletion. Do not make their prose durable via this workset path.
        require(not j.get("followup",thread),"impression_paired_source")
    if previous is None:
        require(value["assessment"]=="tentative","impression_initial")
    else:
        require(value["cue"]==previous["cue"] and old_support<=support and
                old_challenge<=challenge,"impression_lineage")
        altered=value["statement"]!=previous["statement"]
        require((altered and value["assessment"]=="revised")
                or (not altered and value["assessment"]!="revised")
                or (not altered and previous["assessment"]=="revised"),
                "impression_statement")
        require(bool(new) or altered,"impression_unchanged")
    return new


def impression_stale(j, claim, pending=(), *, claim_sources=()):
    """Follow verified interpretation citations back to their living sources."""
    todo = [(claim, set(claim_sources))]
    details = {}
    checked_claims = set()
    while todo:
        claim, typed = todo.pop()
        cited = set(claim["supports"]) | set(claim["challenges"])
        for ref in cited:
            if ref not in details:
                if len(details) >= IMPRESSION_SOURCE_BUDGET:
                    return True
                details[ref] = j.detail(ref)
            detail = details[ref]
            tid = detail["facts"]["thread"]
            current = j.get("workset", tid)
            thread = j.get("thread", tid)
            if (not current or not thread or not set(thread.domains)<=set(current.domains)
                    or j.get("followup", tid) or not note_live(j, current.data, pending)):
                return True
            if current.ref in cited and (ref not in typed or (current.ref!=ref and current.ref in typed)):
                # A separately cited typed replacement is checked in its own right.
                continue
            if not set(current.domains)<=set(j.events[ref]["domains"]):
                return True
            cited_work = next((c["data"] for c in detail["changes"]
                               if c["collection"]=="workset" and c["id"]==tid), None)
            if cited_work and not note_live(j,cited_work,pending):
                return True
            prior = cited_work["material"] if cited_work else None
            new = current.data["material"]
            if ref in typed:
                if not prior or not prior.get("impression") or prior["impression"]!=new.get("impression"):
                    return True
                if ref not in checked_claims:
                    # Follow the cited signed version. Its own citation edges
                    # predate it, including when the source row is still current.
                    checked_claims.add(ref)
                    todo.append((prior["impression"],set(cited_work.get("impression_claim_sources",()))))
            if current.ref not in cited:
                # A plain excerpt retains its meaning through metadata and later reflection.
                field = next((k for k in ("note","page","draft","position") if prior and k in prior),None)
                if ((prior.get(field) != new.get(field)) if field else (prior != new)):
                    return True
    return False


def workset_impression_stale(j, work, pending=()):
    claim=work["material"].get("impression")
    return bool(claim and impression_stale(j,claim,pending,
                                          claim_sources=work.get("impression_claim_sources",())))


def superseded_impression(j, work, pending=()):
    if workset_impression_stale(j, work, pending):
        claim = work["material"]["impression"]
        return dict(status="superseded", cue=claim["cue"],
                    supports=claim["supports"], challenges=claim["challenges"])
    return None


def note_live(j, work, pending=()):
    """Recheck exact covered inputs and request-scoped withdrawals."""
    from .inbox import stream_fence
    for stream, ident in work.get("note_observations", {}).items():
        head = j.get("stream", stream)
        if not head or head.data["id"] != ident or stream_fence(stream) in pending:
            return False
    return note_withdrawals_current(j, work, pending)


def has_action_inputs(action):
    return bool(action.get("note_observations") or action.get("archive_impressions"))


def action_inputs_live(j, action, pending=()):
    from .recall import archive_impressions_live
    proofs = action.get("archive_impressions")
    return note_live(j,action,pending) and (not proofs or archive_impressions_live(j,proofs,pending))


def note_actions_live(j, actions, pending=()):
    """Recheck source-bound commands and their output before reusing native history."""
    for ident in actions:
        action = j.get("action", ident)
        if not action or not action_inputs_live(j,action.data,pending):
            return False
    return True


def feedback_note_actions(j, proofs):
    return [ident for ident, _ in proofs if has_action_inputs(j.get("action", ident, required=True).data)]


def presented_note_inputs(j, unit, ids, domains, pending=()):
    """Resolve model-supplied IDs in this request's signed and delivered deltas."""
    from .cwm_scope import OBSERVER, REPORT
    from .inbox import stream_fence
    ids = unique_ids(ids, 16, 1)
    manifest = unit["manifest"]
    require(unit["role"] == "monolith" and unit["state"] == "completed"
            and unit.get("presented") is not None and not manifest.get("side_draft")
            and not manifest.get("read_test") and set(ids) <= set(manifest["shown"]), "note_inputs")
    delivered = {part["id"]: part["refs"] for part in manifest["included"] if part["kind"] == "delta"}
    bound, refs = {}, []
    for ident in ids:
        row = j.get("inbox", ident)
        require(row and delivered.get(ident) == [row.ref] and set(row.domains) <= set(domains), "note_inputs")
        obs = row.data["observation"]
        stream = key("segment", obs["source"], obs["segment"])
        head = j.get("stream", stream)
        require(obs["source"] not in ("paired.dm", OBSERVER, REPORT) and obs["threads"] == [unit["thread"]]
                and obs["phase"] in ("final", "edited") and obs["coverage"] == "covered"
                and head and head.data["id"] == ident and stream_fence(stream) not in pending, "note_inputs")
        bound[stream] = ident
        refs.append(row.ref)
    return bound, refs


def presented_material(j, work):
    if note_live(j, work):
        return work["material"]
    return {field: value for field, value in work["material"].items() if field != "note"}


def image_recall_current(j, ref, tid, domains, pending=()):
    row = j.get("workset", tid)
    thread = j.get("thread", tid)
    return bool(row and thread and row.ref == ref and set(row.domains+thread.domains) <= set(domains)
                and not j.get("followup", tid) and note_live(j, row.data, pending))


def image_recall_live(j, domains, sources, claims, intentions=None, *, pending=()):
    """Every shown excerpt and traversed claim still has the same provenance."""
    with j._mutex:
        if not all(image_recall_current(j,ref,tid,domains,pending) for ref,tid in sources.items()):
            return False
        if intentions:
            from .common_workspace import current_intention
            for ref,thread_ref in intentions.items():
                tid=sources.get(ref)
                t=j.get("thread",tid) if tid else None
                w=j.get("workset",tid) if tid else None
                if not t or t.ref!=thread_ref or not current_intention(j,t,w,domains):
                    return False
        for ref,tid in claims.items():
            if sources.get(ref)!=tid:
                return False
            row=j.get("workset",tid)
            claim=row.data["material"].get("impression") if row and row.ref==ref else None
            if not claim or workset_impression_stale(j,row.data,pending):
                return False
        return True


def image_impression_sources(j, unit):
    """Complete recall excerpts in this settled, scoped request, still current."""
    if unit.get("presented") is None or unit["role"] != "monolith":
        return set()
    eligible = set()
    for card in unit["manifest"]["included"]:
        if card["kind"] != "image_workspace":
            continue
        for ref, tid in card.get("recalls", {}).items():
            if ref in card["refs"] and image_recall_current(j,ref,tid,card["domains"]):
                eligible.add(ref)
    return eligible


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
    if "impression" in p:
        impression(p["impression"])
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
                  "receipts", "versions", "artifacts"),
           ("note_observations", "note_withdrawals", "impression_claim_sources"))
    require(data["schema"] == WORK, "workset_version")
    integer(data["revision"], 1)
    fields(data["material"], (), CONTENT)
    if data["material"]:
        validate_delta(data["material"])
    if "impression_claim_sources" in data:
        claim = data["material"].get("impression")
        sources = set(unique_ids(data["impression_claim_sources"],32,1))
        require(claim and sources <= set(claim["supports"]+claim["challenges"]), "impression_claim_sources")
    if "note_observations" in data:
        bound = data["note_observations"]
        require(type(bound) is dict and 0 < len(bound) <= 16 and "note" in data["material"], "note_observations")
        for stream, ident in bound.items():
            uid(stream)
            uid(ident)
    withdrawals = data.get("note_withdrawals", {})
    require(type(withdrawals) is dict and (not withdrawals or "note" in data["material"]), "note_withdrawals")
    for resource, version in withdrawals.items():
        require(resource.startswith(WITHDRAWAL_PREFIX), "note_withdrawals")
        integer(version, 0)
    require(len(canonical(data).encode()) <= MATERIAL_LIMIT, "workset_full")
    return data


def note_source(work):
    """Notes from older revisions have unknown provenance. Keep them intact."""
    if "note" not in work["material"]:
        return None
    latest = work["artifacts"][-1] if work["artifacts"] else {}
    return latest.get("note_source", "earlier")



def note_withdrawals_current(j, work, pending=()):
    for resource, version in work.get("note_withdrawals", {}).items():
        row = j.get("dependency", resource)
        if resource in pending or (row.version if row else 0) != version:
            return False
    return True


class Threads:
    def __init__(self, journal):
        self.j = journal

    def get(self, tid):
        t = self.j.get("thread", uid(tid), required=True)
        w = self.j.get("workset", tid, required=True)
        require(t.data["schema"] == THREAD and t.data["id"] == tid and
                t.version == t.data["revision"] and t.data["workset"] == w.ref,
                "thread_version")
        one(t.data["state"], (*STATES, "waiting"))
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
        require("status" not in p and "impression" not in p, "open_state")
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
               handoff=False, impression_refs=(), note_observations=None, note_inputs=None, pending_inputs=()):
        """A partial material update; retain earlier versions and distinguish inference from result."""
        with self.j._mutex:
            return self._revise(tid, expected, delta, refs, unit, receipts, versions, handoff,
                                impression_refs, note_observations, note_inputs, pending_inputs)

    def _revise(self, tid, expected, delta, refs, unit, receipts, versions, handoff, impression_refs,
                note_observations, note_inputs, pending_inputs):
        p = validate_delta(delta)
        t, w = self.get(tid)
        if t.version != integer(expected, 1):
            self.j.emit("workset.conflict", refs=[t.ref, *refs],
                        facts=dict(thread=tid, expected=expected, actual=t.version, proposal=hashed(p)))
            raise Rejected("stale_revision")
        require(t.data["state"] != "archived" and not t.data["waiting"], "thread_held")
        migration = self.j.get("migration", tid)
        require(not migration or migration.data["state"] != "prepared", "migration_frozen")
        bound = w.data.get("note_observations", {})
        if note_observations is not None:
            from .grounded_motivation import observation
            require(unit is None and not handoff and "note" in p, "note_observations")
            note_refs = unique_ids(list(note_observations), 16)
            bound = {}
            for ref in note_refs:
                sample = observation(self.j, ref, set(t.domains+w.domains))
                require(sample and sample[0]["threads"] == [tid], "note_observations")
                report, _ = sample
                stream = key("segment", report["source"], report["segment"])
                bound[stream] = key("input", report["source"], report["segment"], report["revision"])
            refs = [*refs, *note_refs]
        shown_by_image = set()
        if unit:
            u = self.j.get("unit", uid(unit), required=True)
            from .sessions import session_key
            binding=self.j.get("session",session_key(tid,u.data["role"]),required=True)
            require(u.data["thread"] == tid and u.data["revision"] == expected
                    and u.data["state"] == "completed" and not u.data["manifest"].get("read_test")
                    and not u.data["manifest"].get("side_draft")
                    and u.data["epoch"]==self.j.epoch and u.data["grant"]==self.j.grant
                    and u.data["session"]==binding.data["id"] and binding.data["status"] in ("cold","warm")
                    and u.data["generation"]==binding.data["generation"], "semantic_source")
            refs = [*refs, u.ref]
            if "impression" in p:
                shown_by_image = image_impression_sources(self.j, u.data)
                if shown_by_image:
                    for resource, version in u.data["readset"].items():
                        row = self.j.get("dependency", resource)
                        require((row.version if row else 0) == version, "stale_impression_readset")
        for rid in receipts:
            event = self.j.events[uid(rid)]
            require(event["kind"] in ("action.terminal", "action.reconciled"), "not_receipt")
        if note_inputs is not None:
            require(unit and not handoff and "note" in p and len(receipts) == 1, "note_inputs")
            detail = self.j.detail(receipts[0])
            receipt = next((entry["data"] for entry in detail["changes"] if entry["collection"] == "action"), {})
            require(receipt.get("request") == unit and receipt.get("thread") == tid
                    and receipt.get("state") == "finished" and receipt.get("rc") == 0
                    and not receipt.get("pending") and not receipt.get("partial"), "note_inputs")
            bound, evidence = presented_note_inputs(self.j, u.data, list(note_inputs),
                                                    set(t.domains+w.domains), pending_inputs)
            refs = [*refs, *evidence]
        elif unit and "note" in p:
            recalled = {stream: ident for part in u.data["manifest"]["included"]
                        if part["kind"] == "image_workspace"
                        for stream, ident in part.get("note_observations", {}).items()}
            if recalled:
                bound = {**bound, **recalled}
                require(note_live(self.j, {"note_observations": bound}, pending_inputs), "note_inputs")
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
        new_impression_refs=()
        if "impression" in p:
            explicit_refs = set(impression_refs)
            new_impression_refs=sorted(impression_revision(self.j,p["impression"],
                                       w.data["material"].get("impression"),
                                       explicit_refs|shown_by_image))
        workspace_citations = sorted(shown_by_image.intersection(new_impression_refs))
        archive_citations = set()
        if workspace_citations:
            require(bool(receipts), "image_impression_receipt")
        if unit and new_impression_refs:
            from .recall import archive_impressions_live
            for rid in receipts:
                detail = self.j.detail(rid)
                ident = detail["facts"].get("action")
                action = next((c["data"] for c in detail["changes"]
                               if c["collection"] == "action" and c["id"] == ident), {})
                finished = (action.get("request")==unit and action.get("thread")==tid
                            and action.get("state")=="finished" and action.get("rc")==0
                            and not action.get("pending"))
                if workspace_citations:
                    require(finished,"image_impression_receipt")
                if finished and not action.get("partial") and (proofs := action.get("archive_impressions")):
                    # A fragment alone cannot authorize a new citation. A full
                    # returned row still has to be used by the new impression.
                    used = set(new_impression_refs).intersection(explicit_refs,proofs)
                    if used:
                        require(archive_impressions_live(self.j,{ref:proofs[ref] for ref in used},pending_inputs),
                                "stale_archive_impression")
                        archive_citations.update(used)
        causes = list(dict.fromkeys([t.ref, w.ref, *refs, *p.get("evidence", []),
                                    *receipts, *new_impression_refs]))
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
        if workspace_citations:
            artifacts[-1]["workspace_citations"] = workspace_citations
        if source:
            artifacts[-1]["note_source"] = source
        lost = []
        for key_, values, cap in (("coverage", coverage, 64), ("receipts", history, 24),
                                  ("artifacts", artifacts, 16)):
            if len(values) > cap:
                lost.append(dict(section=key_, earlier=w.ref, omitted=len(values)-cap))
        work = dict(w.data, revision=w.version+1, material=materials,
                    versions={**w.data["versions"], **(versions or {})},
                    receipts=history[-24:], coverage=coverage[-64:],
                    artifacts=artifacts[-16:], unavailable=lost)
        cited_claims = archive_citations.copy()
        if workspace_citations:
            presented_claims = {ref for part in u.data["manifest"]["included"] if part["kind"]=="image_workspace"
                                for ref in part.get("recall_claims",{})}
            cited_claims.update(presented_claims.intersection(workspace_citations))
        if cited_claims:
            work["impression_claim_sources"] = sorted(cited_claims | set(w.data.get("impression_claim_sources",())))
        if bound:
            work["note_observations"] = bound
        else:
            work.pop("note_observations", None)
        if "note" in p:
            # Only a presented request supplies scoped withdrawal versions.
            pins = {key: version for key, version in u.data["readset"].items()
                    if key.startswith(WITHDRAWAL_PREFIX)} if unit else {}
            if pins:
                work["note_withdrawals"] = pins
                require(note_withdrawals_current(self.j, work, pending_inputs), "stale_note_readset")
            else:
                work.pop("note_withdrawals", None)
        validate_work(work)
        changes = [change("thread", tid, t, thread), change("workset", tid, w, work)]
        if "impression" in materials:
            dependency = "impression."+tid
            changes.append(change("dependency",dependency,self.j.get("dependency",dependency),
                                  dict(workset=event)))
        self.j.emit("workset.committed", changes, causes,
                    dict(thread=tid, unit=unit, changed=sorted(p), previous=w.ref,
                         **({"workspace_citations":workspace_citations} if workspace_citations else {}),
                         **({"archive_impression_citations":sorted(archive_citations)} if archive_citations else {})),
                    event=event)
        return event

    def transition(self, tid, revision, status, reason, *, jobs=(), refs=(), eligible=None,
                   image_cursor=None, peer_access=None, image_access=None):
        t, _ = self.get(tid)
        one(status, STATES)
        require(t.version == integer(revision, 1) and t.data["state"] != "archived", "stale_revision")
        require(not jobs, "waiting_conditions")
        if eligible is not None:
            timestamp(eligible)
        data = dict(t.data, state=status, waiting=[], reason=prose(reason, 512),
                    revision=t.version+1, eligible_at=eligible)
        updates=[change("thread",tid,t,data)]
        if image_cursor is not None:
            k=key("image-dmn",self.j.control.root)
            before,value_=image_cursor
            updates.append(change("cursor",k,before,value_))
        if image_access is not None:
            ident, record = image_access
            require(image_cursor is not None and status == "runnable" and not self.j.get("access", ident),
                    "image_activation_access")
            updates.append(change("access", ident, None, record))
        if peer_access is not None:
            previous,value_ = peer_access
            updates.append(change("access","peer-relay."+tid,previous,value_))
        return self.j.emit("thread."+("resumed" if status == "runnable" else status),
                           updates,[t.ref,*refs],dict(thread=tid))

    def link(self, tid, revision, related, *, refs=()):
        t, _ = self.get(tid)
        other, _ = self.get(related)
        require(tid != related and t.version == integer(revision, 1) and t.data["state"] != "archived",
                "thread_link")
        links = list(dict.fromkeys([*t.data["related"], related]))
        require(len(links) <= 32, "link_limit")
        return self.j.emit("thread.linked", [change("thread", tid, t, dict(t.data,
                            revision=t.version+1, related=links))], [t.ref, other.ref, *refs])

    def portable(self, tid, *, abbreviated=False):
        t, w = self.get(tid)
        material = presented_material(self.j, w.data)
        work = w.data
        provenance = ("note_observations", "note_withdrawals", "impression_claim_sources")
        if abbreviated:
            work = dict(page=material.get("page"), missing="summary_only")
        elif any(key in work for key in provenance):
            work = {key: value for key, value in work.items() if key not in provenance}
            work["material"] = material
        view = dict(thread=tid, revision=t.version, topic=t.data["topic"], goal=t.data["goal"],
                    next_action=t.data["next_action"], workset=work,
                    work_ref=w.ref, thread_ref=t.ref, waiting=t.data["waiting"],
                    domains=sorted(set(t.domains+w.domains)))
        if not abbreviated and "note" in material and note_source(w.data):
            view["note_source"] = note_source(w.data)
        if "note" in w.data["material"] and "note" not in material:
            view["note_withheld"] = True
            if not note_withdrawals_current(self.j, w.data):
                view["note_status"] = "source_withdrawn"
        return view

    def focus(self, tid, *, abbreviated=False):
        """Show usable current material while keeping the signed claim lineage."""
        with self.j._mutex:
            view = self.portable(tid, abbreviated=abbreviated)
            work = view["workset"]
            material = work.get("material", {})
            if "impression" in material and (status := superseded_impression(self.j, self.get(tid)[1].data)):
                current = dict(material)
                del current["impression"]
                view["workset"] = dict(work, material=current)
                view["impression_status"] = status
            return view
