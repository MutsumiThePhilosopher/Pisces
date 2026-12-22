"""Disposable current-workset cue coordinates, fed by verified Journal reduction.

Only HMAC anchors and coordinates survive indexing. Text and authority remain
in the signed workset. Exact cue candidate generation is bounded, not semantic.
"""
from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass
from heapq import merge
import hmac
from itertools import islice

from ..codec import require
from .cognition_memory import MAX_SOURCE_CHARS, _norm
from .journal import seal

FIELDS=("note","page","draft","position")
# A disposable accelerator must never grow without bound on long histories.
# This counts source-anchor memberships (not a claimed exact RSS estimate).
MAX_MEMBERSHIPS=1_048_576
MAX_INDEX_CANDIDATES=96


def fact_texts(work):
    material=work["material"]
    values={}
    for field in FIELDS:
        if field in material:
            values["workset"]=material[field]
            break
    if claim:=material.get("impression"):
        values["impression"]=claim["cue"]+" "+claim["statement"]
    return values


@dataclass(frozen=True)
class Fact:
    seq: int
    thread: str
    ref: str
    kind: str
    domains: tuple
    anchors: frozenset
    proof: str

    def coordinate(self):
        return (self.seq,self.thread,self.kind)

    def body(self):
        return [self.seq,self.thread,self.ref,self.kind,self.domains]


class CurrentFacts:
    def __init__(self,control):
        self.control=control
        self.rows={}
        self.postings={}
        self.memberships=0
        self.coordinates={}
        self.refs={}
        self.dense=None

    def anchor(self,text):
        return hmac.digest(self.control.secret,b"pisces.current-fact-anchor/1\0"+text.encode(),"sha256")

    def keys(self,text):
        text=_norm(text[:MAX_SOURCE_CHARS])
        return frozenset(self.anchor(text[i:i+n]) for n in (1,2,3) for i in range(len(text)-n+1))

    def remove(self,tid,kind):
        old=self.rows.pop((tid,kind),None)
        if not old:
            return
        bucket=self.postings[old.domains]
        coordinate=old.coordinate()
        self.refs.pop((old.ref,old.kind),None)
        coords=self.coordinates[old.domains]
        i=bisect_left(coords,coordinate)
        require(i<len(coords) and coords[i]==coordinate,"fact_index")
        coords.pop(i)
        if not coords:
            del self.coordinates[old.domains]
        if self.dense is not None:
            try:
                self.dense.remove(old)
            except (ValueError,TypeError,KeyError,AttributeError):
                self.dense=None
        for anchor in old.anchors:
            rows=bucket[anchor]
            i=bisect_left(rows,coordinate)
            require(i<len(rows) and rows[i]==coordinate,"fact_index")
            rows.pop(i)
            if not rows:
                del bucket[anchor]
        self.memberships-=len(old.anchors)
        if not bucket:
            del self.postings[old.domains]

    def insert(self,seq,tid,ref,kind,domains,anchors):
        require(self.memberships+len(anchors)<=MAX_MEMBERSHIPS,"fact_index_capacity")
        body=[seq,tid,ref,kind,domains]
        fact=Fact(*body,anchors,seal(self.control,["current-fact-coordinate/1",body]))
        self.rows[tid,kind]=fact
        self.refs[ref,kind]=fact
        insort(self.coordinates.setdefault(domains,[]),fact.coordinate())
        bucket=self.postings.setdefault(domains,{})
        for anchor in anchors:
            insort(bucket.setdefault(anchor,[]),fact.coordinate())
        self.memberships+=len(anchors)

    def consume(self,event,payload,current):
        changes={}
        for entry in payload["changes"]:
            if entry["collection"] in ("thread","workset","followup"):
                changes.setdefault(entry["id"],{})[entry["collection"]]=entry["data"]
        for tid,new in changes.items():
            prior_t=current.get(("thread",tid))
            prior_w=current.get(("workset",tid))
            t=new.get("thread",prior_t.data if prior_t else None)
            w=new.get("workset",prior_w.data if prior_w else None)
            blocked="followup" in new or current.get(("followup",tid)) is not None
            if not t or not w or blocked or "workset" in new and event["kind"] not in ("thread.created","workset.committed"):
                for kind in ("workset","impression"):
                    self.remove(tid,kind)
                continue
            domains=tuple(sorted(set(event["domains"] if "thread" in new else prior_t.domains)|
                                set(event["domains"] if "workset" in new else prior_w.domains)))
            if "workset" not in new:
                # Only the current scope changed; relocate coordinates without
                # repeating tokenization or reading any historical attachment.
                for kind in ("workset","impression"):
                    old=self.rows.get((tid,kind))
                    if old and old.domains!=domains:
                        self.remove(tid,kind)
                        self.insert(old.seq,tid,old.ref,kind,domains,old.anchors)
                continue
            for kind in ("workset","impression"):
                self.remove(tid,kind)
            for kind,text in fact_texts(w).items():
                anchors=self.keys(text)
                if anchors:
                    self.insert(event["seq"],tid,event["event"],kind,domains,anchors)

    def verified(self,coordinate,allowed):
        seq,tid,kind=coordinate
        fact=self.rows.get((tid,kind))
        require(type(fact) is Fact and coordinate==fact.coordinate()
                and set(fact.domains)<=set(allowed) and hmac.compare_digest(fact.proof,
                   seal(self.control,["current-fact-coordinate/1",fact.body()])),"fact_index")
        return fact

    def count(self,allowed):
        return sum(len(rows) for domains,rows in self.coordinates.items() if set(domains)<=set(allowed))

    def semantic_page(self,allowed,after,limit):
        # Cursor is a local hint only; never a source credential. Bisect
        # each authorized chronological partition, not raw history.
        from .semantic_fact_cache import PAGE
        require(type(limit) is int and 0<limit<=PAGE,"fact_index")
        def tail(rows):
            start=bisect_right(rows,after) if after is not None else 0
            for i in range(start,len(rows)):
                yield rows[i]
        sequences=(tail(rows) for domains,rows in self.coordinates.items() if set(domains)<=set(allowed))
        return tuple(self.verified(c,allowed) for c in islice(merge(*sequences),limit))

    def by_ref(self,ref,kind,allowed):
        fact=self.refs.get((ref,kind))
        if type(fact) is not Fact or (fact.ref,fact.kind)!=(ref,kind) or not set(fact.domains)<=set(allowed):
            return None
        return self.verified(fact.coordinate(),allowed)

    def semantic(self,query,allowed,encoder,read_text):
        from .semantic_fact_cache import SemanticFacts
        if self.dense is None or self.dense.encoder is not encoder:
            self.dense=SemanticFacts(encoder)
        return self.dense.lookup(self,query,allowed,read_text)

    def lookup(self,query,allowed):
        """Rarest required substring anchor, newest first, at most 96 coordinates.

        No full posting intersection or historical order scan. A common anchor
        may omit an older matching record; caller verifies exact full cue.
        """
        if type(query) is not str or len(query)>512:
            return ()
        words=_norm(query).strip().split()
        if not words:
            return ()
        scopes=[bucket for scope,bucket in self.postings.items() if set(scope)<=set(allowed)]
        anchors={self.anchor(word[i:i+min(3,len(word))]) for word in words
                 for i in range(len(word)-min(3,len(word))+1)}
        choices=min(((sum(len(bucket.get(a,())) for bucket in scopes),a) for a in anchors),default=None)
        if not choices or not choices[0]:
            return ()
        anchor=choices[1]
        out=[]
        for coordinate in islice(merge(*(reversed(bucket.get(anchor,())) for bucket in scopes),reverse=True),MAX_INDEX_CANDIDATES):
            fact=self.verified(coordinate,allowed)
            require(anchor in fact.anchors,"fact_index")
            out.append(fact)
        return tuple(out)
