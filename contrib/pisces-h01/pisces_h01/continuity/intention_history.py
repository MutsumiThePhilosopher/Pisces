"""Explicit historical intention lookup over the one verified Journal.

The index carries only sequence/receipt/thread coordinates and field origins.
It is derived during verified replay, never persisted, and never grants access.
A lookup is one bounded page; there is no automatic historical nomination.
"""
from bisect import bisect_left, insort
from dataclasses import dataclass
import hmac
from heapq import merge

from ..codec import canonical, fields, hashed, require, uid
from .journal import digest, integer, seal
from .recall import SCAN_LIMIT, cue_terms, normalize, cursor

INTENTION_FIELDS = ("goal", "next_action", "questions", "open", "continuations")
THREAD_FIELDS = ("goal", "next_action")


def values(thread, work):
    return {**{k: thread.get(k) for k in THREAD_FIELDS},
            **{k: work["material"].get(k) for k in INTENTION_FIELDS if k not in THREAD_FIELDS}}


@dataclass(frozen=True)
class Coordinate:
    seq: int
    event: str
    thread: str
    origins: tuple
    proof: str

    def body(self):
        return [self.seq, self.event, self.thread, self.origins]


class IntentIndex:
    def __init__(self, control):
        self.control = control
        self.seqs = []
        self.by_seq = {}
        self.origins = {}
        self.by_thread = {}
        self.by_scope = {}
        self.scope = {}
        self.blocked = set()
        self.lifecycle = {}
        self.receipts = {}
        from .current_fact_index import CurrentFacts
        self.facts = CurrentFacts(control)
        from .workset_history import WorksetHistory
        self.history = WorksetHistory(control)

    def _move(self, tid, scope):
        old = self.scope.get(tid)
        if old == scope:
            return
        for seq in self.by_thread.get(tid, ()):
            if old is not None:
                bucket = self.by_scope[old]
                at=bisect_left(bucket,seq)
                require(at<len(bucket) and bucket[at]==seq,"intent_index")
                bucket.pop(at)
            if scope is not None:
                insort(self.by_scope.setdefault(scope, []),seq)
        self.scope[tid]=scope

    def consume(self, event, payload, current):
        # Replay is the only writer. No attachments reopened and no prose retained.
        if self.facts is not None:
            try:
                self.facts.consume(event,payload,current)
            except Exception:
                # Current cue acceleration is independently disposable. The
                # historical intention index and authoritative replay survive.
                self.facts=None
        if self.history is not None:
            try:
                self.history.consume(event,payload)
            except Exception:
                # Historical coordinate acceleration never becomes a second
                # fact store or interrupts authoritative signed reduction.
                self.history=None
        changed_threads={}
        labels=tuple(event["domains"])
        for change in payload["changes"]:
            collection, tid, data = change["collection"],change["id"],change["data"]
            if collection=="action" and event["kind"] in ("action.terminal","action.reconciled"):
                if data.get("state")=="finished" and data.get("rc")==0 and not data.get("pending"):
                    self.receipts[event["event"]]=(data.get("request"),data.get("thread"))
            if collection in ("thread","workset","followup","migration"):
                changed_threads.setdefault(tid,set()).update(labels)
                if collection in ("followup","migration"):
                    self.blocked.add(tid)
                if collection=="thread":
                    history=self.lifecycle.setdefault(tid,([],[]))
                    if not history[1] or history[1][-1][1]!=data.get("state"):
                        history[0].append(event["seq"])
                        body=(event["event"],data.get("state"))
                        history[1].append((*body,seal(self.control,["intent-state/1",tid,event["seq"],body])))
        for tid, domains in changed_threads.items():
            for c in ("thread","workset"):
                row=current.get((c,tid))
                if row:
                    domains.update(row.domains)
            self._move(tid,None if tid in self.blocked else tuple(sorted(domains)))
        if event["kind"] not in ("thread.created", "workset.committed"):
            return
        tid = payload["facts"].get("thread")
        changes = {c["collection"]: c["data"] for c in payload["changes"] if c["id"] == tid}
        if "thread" not in changes or "workset" not in changes:
            return  # other legacy signed event shapes remain replayable
        old_t, old_w = current.get(("thread", tid)), current.get(("workset", tid))
        previous = values(old_t.data, old_w.data) if old_t and old_w else {}
        updated = values(changes["thread"], changes["workset"])
        explicit = set(payload["facts"].get("changed", ()))
        changed = {k for k, v in updated.items() if v != previous.get(k)
                   or (k in explicit and (v or previous.get(k)))}
        if not changed:
            return
        # A unit-bound receipt proves a signed commit, not the exact command
        # text or the identity of a human speaker. Do not infer either.
        unit_id=payload["facts"].get("unit")
        unit=current.get(("unit",unit_id))
        from .journal import parents
        receipts=set(changes["workset"].get("receipts",())) & set(parents(event,payload))
        verified=bool(unit and unit.data.get("role")=="monolith" and
                      unit.data.get("state")=="completed" and unit.data.get("thread")==tid and
                      any(self.receipts.get(ref)==(unit_id,tid) for ref in receipts))
        kind="signed_unit_receipt_commit" if verified else "signed_explicit_write"
        origins = dict(self.origins.get(tid, ()))
        origins.update((k,(event["event"],event["seq"],kind)) for k in changed)
        self.origins[tid] = tuple(sorted(origins.items()))
        body = [event["seq"], event["event"], tid, self.origins[tid]]
        coord = Coordinate(*body, seal(self.control, ["intent-coordinate/1", body]))
        self.seqs.append(coord.seq)
        self.by_seq[coord.seq] = coord
        self.by_thread.setdefault(tid,[]).append(coord.seq)
        scope=self.scope.get(tid)
        if scope is not None:
            self.by_scope.setdefault(scope,[]).append(coord.seq)

    def slice(self, before, allowed, tid=None):
        """Scope partition + optional exact thread seek; bounded Unicode cue scan.

        The index is an accelerator, not a completeness proof. We never
        traverse the full journal order, even for an empty/no-cue lookup.
        """
        if tid is not None:
            scope=self.scope.get(tid)
            buckets=[self.by_thread.get(tid,())] if scope is not None and set(scope)<=allowed else []
        else:
            buckets=[v for scope,v in self.by_scope.items() if set(scope)<=allowed]
        def backwards(bucket):
            pos=bisect_left(bucket,before)
            for n in range(pos-1,max(-1,pos-SCAN_LIMIT-1),-1):
                yield bucket[n]
        from itertools import islice
        for seq in islice(merge(*(backwards(b) for b in buckets),reverse=True),SCAN_LIMIT):
            coord = self.by_seq.get(seq)
            require(type(coord) is Coordinate and coord.seq == seq and
                    hmac.compare_digest(coord.proof, seal(self.control,
                                        ["intent-coordinate/1", coord.body()])), "intent_index")
            yield coord

    def state_as_of(self, j, tid, anchor):
        seqs, values=self.lifecycle[tid]
        pos=bisect_left(seqs,anchor)
        if not pos:
            return None
        seq=seqs[pos-1]
        event,state,proof=values[pos-1]
        require(j.events.get(event,{}).get("seq")==seq and
                hmac.compare_digest(proof,seal(self.control,["intent-state/1",tid,seq,(event,state)])),"intent_index")
        return state


def _source(j, coord, allowed):
    """Authenticate metadata and LIVE scope before any historical detail read."""
    event = j.events.get(coord.event)
    require(event and event["seq"] == coord.seq and
            event["kind"] in ("thread.created", "workset.committed"), "intent_index")
    t = j.records.get(("thread", coord.thread))
    w = j.records.get(("workset", coord.thread))
    if (not t or not w or not set(event["domains"]) <= allowed or
            not set(t.domains) <= allowed or not set(w.domains) <= allowed or
            j.records.get(("followup", coord.thread)) or j.records.get(("migration", coord.thread))):
        return None
    for _, (ref, seq, _) in coord.origins:
        origin = j.events.get(ref)
        require(origin and origin["seq"] == seq <= coord.seq and
                origin["kind"] in ("thread.created", "workset.committed"), "intent_index")
        if not set(origin["domains"]) <= allowed:
            return None
    return t, w, event


def _snapshot(j, coord, source, anchor):
    t, w, event = source
    payload = j.detail(coord.event)
    require(payload["facts"].get("thread") == coord.thread, "intent_index")
    changes = {c["collection"]: c["data"] for c in payload["changes"] if c["id"] == coord.thread}
    old_t, old_w = changes["thread"], changes["workset"]
    from .threads import validate_work, note_source
    validate_work(old_w)
    require(old_t["id"] == coord.thread and old_t["workset"] == coord.event, "intent_index")
    origins = dict(coord.origins)
    past = values(old_t, old_w)
    current = values(t.data, w.data)
    current_origins=dict(j.intent_index.origins.get(coord.thread,()))
    active=bool(t.data["state"] in ("runnable","dormant") and any(current.values()))
    def relation(k, origin):
        if not current[k] and past[k]:
            return "cleared"
        if past[k]!=current[k]:
            return "revised"
        return "unchanged" if current_origins.get(k)==origin else "reasserted"
    return dict(kind="intention", step=coord.event, sequence=coord.seq, thread=coord.thread,
                when=event["ingested"], version=old_w["revision"], topic=old_t["topic"],
                fields={k: dict(value=past[k], source=origin[0], source_sequence=origin[1],
                                 source_kind=origin[2], current=relation(k,origin))
                        for k,origin in origins.items()},
                state_at_snapshot=old_t["state"], state_as_of=j.intent_index.state_as_of(j,coord.thread,anchor),
                current_state=t.data["state"], current_recorded_intent=active,
                current_thread_revision=t.version, current_work_ref=w.ref,
                note_source=note_source(old_w),
                status="current_snapshot" if w.ref==coord.event and active else "historical")


def intentions(j, grant, backend, binding, unit, data):
    require(grant.id==j.grant and j.control.cfg["identity_scope"]=="single_user"
            and j.control.identity.name=="pisces" and grant.paired_dm and binding
            and unit["role"]=="monolith" and unit["grant"]==j.grant and unit["epoch"]==j.epoch
            and unit["provider"]==backend.provider and not unit["manifest"].get("read_test"), "history_scope")
    digest(binding)
    authoritative=j.get("unit",unit["request"],required=True)
    require(authoritative.data==unit,"history_scope")
    allowed = set(authoritative.data["manifest"]["domains"])
    backend.allows(allowed,"monolith")
    fields(data,("kind",),("query","thread","as_of","before","offset","limit","page_bytes","record_hash","cursor_token"))
    require(data["kind"]=="intention" and ("query" not in data or data["query"] is not None),"history_query")
    terms = cue_terms(data.get("query"))
    tid = uid(data["thread"]) if "thread" in data else None
    paging = {k:v for k,v in data.items() if k not in ("kind","query","thread","as_of","cursor_token")}
    if "cursor_token" in data:
        token=digest(data["cursor_token"])
        unsigned={k:v for k,v in data.items() if k!="cursor_token"}
        require(hmac.compare_digest(token,seal(j.control,["intent-cursor/1", binding,sorted(allowed),unsigned])),"history_cursor")
    before, offset, limit, size = cursor(paging,grant)
    require(not offset or ("record_hash" in paging and "cursor_token" in data), "history_cursor")
    with j._mutex:
        require(j.intent_index is not None,"history_index_unavailable")
        require(j.get("unit",unit["request"],required=True).data==unit,"history_scope")
        as_of = integer(data.get("as_of",len(j.order)+1), 1, len(j.order)+1)
        before = min(before,as_of)
        result = dict(kind="intention",scope="Explicit saved intentions, nonfactual historical snapshots. Exclusive as_of; current status checked at lookup.",
                      as_of=as_of, revisions=[], partial=False)
        refs=[]
        examined=0
        result["match_status"]="unknown"

        def next_page(before, **more):
            out=dict(kind="intention",as_of=as_of,before=before,**more)
            for k in ("query","thread","limit","page_bytes"):
                if k in data:
                    out[k]=data[k]
            out["cursor_token"]=seal(j.control,["intent-cursor/1", binding,sorted(allowed),out])
            return out

        def continuation(before,**more):
            result.update(partial=True,next=next_page(before,**more))

        def fit(value):
            return len(canonical(value).encode())<=size

        for coord in j.intent_index.slice(before,allowed,tid):
            examined+=1
            if tid is not None and coord.thread!=tid:
                continue
            source=_source(j,coord,allowed)
            if source is None:
                continue
            if offset:
                require(coord.seq+1==before,"history_cursor")
            item=_snapshot(j,coord,source,as_of)
            corpus=[normalize(item["topic"])] if isinstance(item["topic"],str) else []
            for field in item["fields"].values():
                value=field["value"]
                corpus.extend(normalize(x) for x in (value if isinstance(value,list) else [value]) if isinstance(x,str))
            if terms and not all(any(term in x for x in corpus) for term in terms):
                require(not offset,"history_query_cursor")
                continue
            if len(result["revisions"])>=limit:
                continuation(coord.seq+1)
                break
            sources=list(dict.fromkeys([coord.event,*(origin[0] for _,origin in coord.origins)]))
            rows=[*result["revisions"],item]
            # Reserve the real signed cursor and all returned filters, not a
            # guessed byte surcharge. Preserve one complete record or fragment.
            if not offset and fit(dict(result,revisions=rows,match_status="matches",partial=True,
                                       next=next_page(coord.seq+1))):
                result.update(revisions=rows,match_status="matches")
                refs.extend(sources)
                continue
            if result["revisions"]:
                continuation(coord.seq+1)
                break
            text=canonical(item)
            record_hash=hashed(item)
            require(offset<len(text) and (not offset or data.get("record_hash")==record_hash),"history_offset")
            def fragment(n):
                end=offset+n
                nex=(next_page(coord.seq) if end==len(text) else
                     next_page(coord.seq+1,offset=end,record_hash=record_hash))
                return dict(result,fragment=text[offset:end],offset=offset,
                            record_hash=record_hash,record_step=coord.event,
                            partial=True, next=nex,match_status="matches")
            left,right=1,min(len(text)-offset,size)
            require(fit(fragment(1)),"history_page_size")
            while left<right:
                mid=(left+right+1)//2
                if fit(fragment(mid)):
                    left=mid
                else:
                    right=mid-1
            result=fragment(left)
            refs.extend(sources)
            break
        else:
            if examined==SCAN_LIMIT:
                # No speculative 97th coordinate access; next page might be empty.
                continuation(coord.seq)
        require(not offset or "fragment" in result,"history_cursor")
        require(fit(result),"history_page_size")
        return result, list(dict.fromkeys(refs))
