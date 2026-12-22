"""Optional, bounded local semantic coordinate accelerator.

It owns no text or authority. A scoped page is encoded only after the caller
validates actual current evidence. The cache is disposable and can be incomplete.
No network or new dependencies. Hamming-neighbour signature lookup is approximate.
"""
from array import array
from bisect import bisect_left, insort
from collections import OrderedDict
from heapq import merge
from itertools import islice
import math
import random

from .cognition_memory import _embed, _norm, MAX_SOURCE_CHARS
from ..codec import Rejected

PAGE=48
CANDIDATES=96
MAX_ROWS=2048
MAX_FLOATS=2_097_152
CURSORS=16
BITS=8
TABLES=2


class SemanticFacts:
    def __init__(self,encoder):
        self.encoder=encoder
        self.rows={}
        self.buckets={}
        self.cursors=OrderedDict()
        self.dimension=0
        self.planes=()
        self.floats=0

    def _setup(self,dimension):
        self.dimension=dimension
        rng=random.Random(0x70697363)
        self.planes=tuple(tuple(tuple(rng.choice((-1,1)) for _ in range(dimension))
                                for _ in range(BITS)) for _ in range(TABLES))

    def _signatures(self,v):
        return tuple(sum((math.fsum(a*b for a,b in zip(v,p))>=0)<<i
                         for i,p in enumerate(planes)) for planes in self.planes)

    def remove(self,fact):
        row=self.rows.pop(fact.coordinate(),None)
        if row is None:return
        old,v,sigs=row
        for table,sig in enumerate(sigs):
            key=(old.domains,table,sig)
            bucket=self.buckets[key]
            at=bisect_left(bucket,old.coordinate())
            if at==len(bucket) or bucket[at]!=old.coordinate():raise ValueError("semantic coordinate")
            bucket.pop(at)
            if not bucket:del self.buckets[key]
        self.floats-=len(v)

    def _put(self,fact,vector):
        if (fact.coordinate() in self.rows or len(self.rows)>=MAX_ROWS
                or self.floats+len(vector)>MAX_FLOATS or not any(vector)):
            return
        v=array("f",vector)
        sigs=self._signatures(v)
        self.rows[fact.coordinate()]=(fact,v,sigs)
        for table,sig in enumerate(sigs):
            insort(self.buckets.setdefault((fact.domains,table,sig),[]),fact.coordinate())
        self.floats+=len(v)

    def lookup(self,index,query,allowed,read_text):
        if type(query) is not str or not query.strip() or len(query)>512:
            return ()
        scope=tuple(sorted(allowed))
        after=self.cursors.pop(scope,None)
        try:
            page=index.semantic_page(allowed,after,PAGE)
        except (Rejected,TypeError,ValueError,KeyError,AttributeError):
            return ()
        # Cyclic bounded coverage: newly relocated scopes and revisions cannot
        # be permanently missed by an advancing cursor. No full replay here.
        self.cursors[scope]=(page[-1].coordinate() if len(page)==PAGE else None)
        while len(self.cursors)>CURSORS:self.cursors.popitem(last=False)
        fresh=[]
        for fact in page:
            if fact.coordinate() not in self.rows:
                text=read_text(fact)
                if isinstance(text,str) and text.strip():
                    fresh.append((fact,_norm(text[:MAX_SOURCE_CHARS])))
        vectors=_embed(self.encoder,[_norm(query).strip(),*(t for _,t in fresh)])
        if not vectors:
            # A failed embed can be tried on a later ordinary local query.
            self.cursors[scope]=after
            return ()
        q,*encoded=vectors
        if self.dimension and len(q)!=self.dimension:
            # Changed adapter output contract: discard derived data rather than
            # comparing incompatible vectors or interpreting them as evidence.
            self.rows.clear();self.buckets.clear();self.cursors.clear();self.floats=0
            self._setup(len(q))
        elif not self.dimension:self._setup(len(q))
        score={}
        def add(fact,v):
            sim=math.fsum(a*b for a,b in zip(q,v))
            if sim>=.35:score[fact.coordinate()]=(sim,fact)
        for (fact,_),v in zip(fresh,encoded,strict=True):
            self._put(fact,v)
            add(fact,v)
        if any(q):
            # Merge two 8-bit signatures and their Hamming-1 neighbours within
            # authorized partitions. Only CANDIDATES posting coordinates read;
            # no scan of cached vectors or entire posting lists.
            keys=[]
            for table,sig in enumerate(self._signatures(q)):
                keys.extend((table,sig^(1<<i)) for i in range(BITS))
                keys.append((table,sig))
            lists=[reversed(self.buckets.get((domains,t,sig),()))
                   for domains in index.coordinates if set(domains)<=set(allowed)
                   for t,sig in keys]
            for coordinate in islice(merge(*lists,reverse=True),CANDIDATES):
                row=self.rows.get(coordinate)
                if row is None:continue
                fact,v,_=row
                try:
                    current=index.verified(coordinate,allowed)
                except (Rejected,TypeError,ValueError,KeyError,AttributeError):
                    continue
                if current==fact:
                    add(fact,v)
        # A bounded page candidate can still be used when the cache reaches
        # its resource limit. Every candidate is reread/rechecked by the caller.
        return tuple(fact for _,fact in sorted(score.values(),
                    key=lambda z:(-z[0],-z[1].seq,z[1].thread,z[1].kind))[:CANDIDATES])
