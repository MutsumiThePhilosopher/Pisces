"""Derived coordinates for every signed workset revision, never a second store."""
from bisect import bisect_left
from dataclasses import dataclass
from heapq import merge
from itertools import islice
import hmac
from ..codec import require
from .journal import seal

MAX_ROWS=1_048_576

@dataclass(frozen=True)
class Revision:
    seq:int
    ref:str
    thread:str
    domains:tuple
    proof:str

    def body(self):
        return [self.seq,self.ref,self.thread,self.domains]


@dataclass(frozen=True)
class Write:
    seq:int
    ref:str
    action:str
    thread:str
    domains:tuple
    proof:str

    def body(self):
        return [self.seq,self.ref,self.action,self.thread,self.domains]


class WorksetHistory:
    def __init__(self,control):
        self.control=control
        self.rows={}
        self.scopes={}
        self.writes={}
        self.write_scopes={}

    def consume(self,event,payload):
        try:
            self._consume_write(event,payload)
        except Exception:
            self.writes=None
            self.write_scopes.clear()
        if event["kind"] not in ("thread.created","workset.committed"):
            return
        tid=payload["facts"].get("thread")
        changes={x["collection"]:x["data"] for x in payload["changes"] if x["id"]==tid}
        if "thread" not in changes or "workset" not in changes:
            return
        require(len(self.rows)<MAX_ROWS and event["seq"] not in self.rows,"history_index_capacity")
        body=[event["seq"],event["event"],tid,tuple(event["domains"])]
        row=Revision(*body,seal(self.control,["workset-history-coordinate/1",body]))
        bucket=self.scopes.setdefault(row.domains,[])
        require(not bucket or bucket[-1]<row.seq,"history_index")
        bucket.append(row.seq)
        self.rows[row.seq]=row

    def _consume_write(self,event,payload):
        if self.writes is not None and event["kind"] in ("action.terminal","action.reconciled"):
            action=payload["facts"].get("action")
            row=next((c["data"] for c in payload["changes"] if c["collection"]=="action" and c["id"]==action),None)
            if (row and row.get("role")=="monolith" and row.get("state")=="finished"
                    and row.get("rc")==0 and row.get("published") and not row.get("partial")
                    and not row.get("pending") and row.get("thread")):
                require(len(self.writes)<MAX_ROWS,"history_index_capacity")
                body=[event["seq"],event["event"],action,row["thread"],tuple(event["domains"])]
                written=Write(*body,seal(self.control,["native-write-coordinate/1",body]))
                bucket=self.write_scopes.setdefault(written.domains,[])
                require(not bucket or bucket[-1]<written.seq,"history_index")
                bucket.append(written.seq);self.writes[written.seq]=written
    def slice(self,before,allowed,limit):
        # A separate one-row lookahead permits exact legacy next cursors without
        # reading the lookahead attachment. Index arrays are chronological.
        def tail(bucket):
            at=bisect_left(bucket,before)
            for i in range(at-1,max(-1,at-limit-1),-1):
                yield bucket[i]
        buckets=(bucket for scope,bucket in self.scopes.items() if set(scope)<=set(allowed))
        for seq in islice(merge(*(tail(b) for b in buckets),reverse=True),limit):
            row=self.rows.get(seq)
            require(type(row) is Revision and row.seq==seq and set(row.domains)<=set(allowed)
                    and hmac.compare_digest(row.proof,seal(self.control,["workset-history-coordinate/1",row.body()])),"history_index")
            yield row

    def write_slice(self,before,allowed,limit):
        require(self.writes is not None,"history_index_unavailable")
        def tail(bucket):
            at=bisect_left(bucket,before)
            for i in range(at-1,max(-1,at-limit-1),-1):
                yield bucket[i]
        buckets=(bucket for scope,bucket in self.write_scopes.items() if set(scope)<=allowed)
        for seq in islice(merge(*(tail(b) for b in buckets),reverse=True),limit):
            row=self.writes.get(seq)
            require(type(row) is Write and row.seq==seq and set(row.domains)<=allowed
                    and hmac.compare_digest(row.proof,seal(self.control,["native-write-coordinate/1",row.body()])),"history_index")
            yield row
