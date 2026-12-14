"""Bounded continuity for an offline, single-writer agent.

Live state, retained episodes and hypotheses have different roles. The
ledger contains only opaque local sequence numbers and source categories.
Only live observations and selected terminal receipts can advance it.
This module does not send external effects or grant execution authority.
"""
from dataclasses import asdict,dataclass,replace
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .backbone import file_id
from .stream import memory_id


KINDS = ("observation","report","receipt")
SCHEMA = 2
RETAIN = 3
RECENT = 32


@dataclass(frozen=True)
class Mark:
    event: int
    source: str
    permitted: bool

    def __post_init__(self):
        if (type(self.event)!=int or not 0<self.event<2**63 or self.source not in KINDS
                or type(self.permitted)!=bool):
            raise ValueError("invalid evidence mark")


@dataclass(frozen=True)
class Request:
    sequence: int
    target: int
    version: int
    issued: float
    expires: float


@dataclass(frozen=True)
class Episode:
    cause: str
    version: int
    seconds: float
    marks: tuple
    state: torch.Tensor


def fingerprint(state):
    return hashlib.sha256(state.contiguous().cpu().numpy().tobytes()).hexdigest()


def evolve(memory,state,vector):
    if (vector.shape!=(memory.c.row-2,) or vector.dtype!=torch.float32 or not torch.isfinite(vector).all()
            or vector.requires_grad):
        raise ValueError("expected one finite frozen percept")
    row = torch.cat([vector,vector.new_tensor([0.,1.])])
    return torch.cat([state[:,1:],row.view(1,1,-1)],1)


def changed_seconds(memory,state,dt):
    if type(dt) not in (float,int) or not math.isfinite(dt) or not 0<=dt<=1.e8:
        raise ValueError("invalid physical time")
    return memory.age(state,torch.tensor([dt],dtype=state.dtype))


def interpret(memory,state,vector):
    """A hypothetical successor is deliberately not an admissible Mark."""
    return Episode("imagined",0,0.,(),evolve(memory,state,vector))


def retained(stamp):
    return replace(stamp,state=stamp.state.clone())


class Life:
    def __init__(self,memory,contract):
        if (not isinstance(contract,str) or len(contract)!=64 or
                any(c not in "0123456789abcdef" for c in contract)):
            raise ValueError("contract must pin all interpreting weights")
        self.memory = memory
        self.contract = contract
        self.state = memory.empty(1)
        self.marks = ()
        self.recent = ()
        self.archive = ()
        self.seconds = 0.
        self.version = self.internal = self.sequence = 0
        self.pending = None
        self.at_issue = None

    def _clear(self):
        self.pending = None
        self.at_issue = None

    def _time(self,dt):
        self.state = changed_seconds(self.memory,self.state,dt)
        self.seconds += dt

    def advance(self,dt):
        self._time(dt)
        if self.pending and self.pending.expires<self.seconds:
            self._clear()

    def think(self,cycles):
        if type(cycles)!=int or cycles<0:
            raise ValueError("invalid number of internal operations")
        self.internal += cycles

    def _known(self,identity):
        return (identity in self.recent or any(m.event==identity for m in self.marks)
                or any(m.event==identity for s in self.archive for m in s.marks))

    def _insert(self,mark,vector):
        self.state = evolve(self.memory,self.state,vector)
        self.marks = (self.marks+(mark,))[-self.memory.c.slots:]
        self.recent = (self.recent+(mark.event,))[-RECENT:]

    def observe(self,mark,vector,elapsed):
        if not isinstance(mark,Mark) or mark.source=="receipt":
            raise ValueError("only a live observation or report may enter this path")
        if self._known(mark.event):
            return False
        aged = changed_seconds(self.memory,self.state,elapsed)
        new = evolve(self.memory,aged,vector)
        self.state = new
        self.seconds += elapsed
        self.marks = (self.marks+(mark,))[-self.memory.c.slots:]
        self.recent = (self.recent+(mark.event,))[-RECENT:]
        self.version += 1
        self._clear()
        return True

    def rights(self):
        allowed = [False]*(self.memory.c.slots-len(self.marks))+[m.permitted for m in self.marks]
        return torch.tensor([allowed],dtype=torch.bool)

    def propose(self,slot,ttl):
        if self.pending is not None:
            raise ValueError("one outstanding proposal")
        if (type(slot)!=int or not 0<=slot<self.memory.c.slots or not self.rights()[0,slot]
                or not math.isfinite(ttl) or ttl<=0):
            raise ValueError("not an accessible target or invalid proposal lifetime")
        self.sequence += 1
        mark = self.marks[slot-self.memory.c.slots]
        self.pending = Request(self.sequence,mark.event,self.version,self.seconds,self.seconds+ttl)
        self.at_issue = self.state.clone()
        return self.pending

    def allowed(self,ticket):
        return (isinstance(ticket,Request) and ticket==self.pending and ticket.version==self.version
                and self.seconds<=ticket.expires and any(m.event==ticket.target and m.permitted for m in self.marks))

    def revoke(self,targets):
        ids = set(targets)
        if not ids or not ids.issubset(m.event for m in self.marks):
            raise ValueError("unknown recipient of revocation")
        self.marks = tuple(replace(m,permitted=False) if m.event in ids else m for m in self.marks)
        self.version += 1
        self._clear()

    def _remember(self,cause):
        # Preserve the contemporaneous interpretation. The wall clock may
        # already have advanced while the operation was still outstanding.
        event = Episode(cause,self.version,self.pending.issued,self.marks,self.at_issue.clone())
        self.archive = (self.archive+(event,))[-RETAIN:]

    def settle(self,ticket,result,elapsed,mark=None,vector=None):
        """A late result has no permission to revise a newer version."""
        if not self.allowed(ticket):
            return "obsolete"
        if result not in ("received","rejected","timeout"):
            raise ValueError("unknown disposition")
        if result=="received":
            if not isinstance(mark,Mark) or mark.source!="receipt" or vector is None:
                raise ValueError("only a returned result carries perceptual evidence")
            evolve(self.memory,self.state,vector)
        elif mark is not None or vector is not None:
            raise ValueError("unsuccessful request cannot return content")
        self.advance(elapsed)
        if not self.allowed(ticket):
            return "expired"
        if result=="received" and self._known(mark.event):
            self._clear()
            return "repeat"
        self._remember(result)
        self._clear()
        self.version += 1
        if result=="received":
            self._insert(mark,vector)
        return result

    def recall(self,offset=-1):
        return retained(self.archive[offset])

    def metadata(self):
        return dict(schema=SCHEMA,code=file_id(__file__),basis=memory_id(self.memory),contract=self.contract,
                    seconds=self.seconds,version=self.version,sequence=self.sequence,internal=self.internal,
                    pending=asdict(self.pending) if self.pending else None,recent=self.recent,
                    marks=list(map(asdict,self.marks)),
                    archive=[dict(cause=s.cause,version=s.version,seconds=s.seconds,marks=list(map(asdict,s.marks)))
                             for s in self.archive])

    def tensors(self):
        result = {"live":self.state.contiguous(),**{f"episode_{i}":s.state.contiguous()
                                               for i,s in enumerate(self.archive)}}
        if self.pending and self.pending.issued!=self.seconds:
            result["at_issue"] = self.at_issue.contiguous()
        return result

    def digest(self):
        payload = [self.metadata(),{k:fingerprint(v) for k,v in self.tensors().items()}]
        return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

    def validate(self):
        def check(marks,state):
            if (state.shape!=(1,self.memory.c.slots,self.memory.c.row) or state.dtype!=torch.float32
                    or not torch.isfinite(state).all() or (state[:,:,-2]<0).any()
                    or len(marks)>self.memory.c.slots or len(set(m.event for m in marks))!=len(marks)):
                raise ValueError("bad carry")
            pad = self.memory.c.slots-len(marks)
            if (state[:,:pad].any() or not (state[:,pad:,-1]==1).all() or
                    (state[:,pad:-1,-2]<state[:,pad+1:,-2]).any()):
                raise ValueError("inconsistent positions")
        check(self.marks,self.state)
        if (len(self.recent)>RECENT or len(set(self.recent))!=len(self.recent)
                or any(type(i)!=int or not 0<i<2**63 for i in self.recent)
                or self.marks and tuple(m.event for m in self.marks)!=self.recent[-len(self.marks):]
                or len(self.archive)>RETAIN or not math.isfinite(self.seconds) or self.seconds<0
                or any(type(v)!=int or v<0 for v in (self.version,self.internal,self.sequence))):
            raise ValueError("inconsistent clocks or evidence IDs")
        last_version,when = -1,0.
        for s in self.archive:
            check(s.marks,s.state)
            if (s.cause not in ("received","timeout","rejected") or not last_version<s.version<self.version
                    or not when<=s.seconds<=self.seconds):
                raise ValueError("invalid provenance or chronology")
            last_version,when = s.version,s.seconds
        if (self.pending is None)!=(self.at_issue is None):
            raise ValueError("lost decision context")
        if (self.pending is not None and (self.pending.sequence!=self.sequence or self.sequence<=0
                or not 0<=self.pending.issued<=self.seconds or self.pending.issued>=self.pending.expires
                or not math.isfinite(self.pending.expires) or not self.allowed(self.pending))):
            raise ValueError("obsolete or ungrounded pending action")
        if self.pending:
            check(self.marks,self.at_issue)
            if (not torch.equal(self.at_issue[:,:,:-2],self.state[:,:,:-2]) or
                    (self.pending.issued==self.seconds and not torch.equal(self.at_issue,self.state))):
                raise ValueError("inconsistent decision context")

    def save(self,path):
        """Publish an immutable safetensors snapshot in one local filesystem."""
        self.validate()
        path = Path(path)
        fd,name = tempfile.mkstemp(dir=path.parent,prefix=".episode-")
        os.close(fd)
        try:
            save_file(self.tensors(),name,metadata={"life":json.dumps(self.metadata(),sort_keys=True)})
            with open(name,"rb") as stream:
                os.fsync(stream.fileno())
            os.link(name,path)
            dirfd = os.open(path.parent,os.O_DIRECTORY)
            try:
                os.fsync(dirfd)
            finally:
                os.close(dirfd)
        finally:
            Path(name).unlink(missing_ok=True)
        return file_id(path)

    @classmethod
    def load(cls,path,memory,contract,expected):
        if Path(path).stat().st_size>1_048_576 or file_id(path)!=expected:
            raise ValueError("snapshot size or digest mismatch")
        life = cls(memory,contract)
        with safe_open(path,framework="pt") as f:
            attrs = f.metadata() or {}
            if set(attrs)!={"life"}:
                raise ValueError("unrecognized metadata")
            meta = json.loads(attrs["life"])
            empty = life.metadata()
            if (set(meta)!=set(empty) or any(meta[k]!=empty[k] for k in ("schema","code","basis","contract"))
                    or len(meta["archive"])>RETAIN):
                raise ValueError("incompatible interpreter")
            expected_names = {"live"}|{f"episode_{i}" for i in range(len(meta["archive"]))}
            if meta["pending"] is not None and meta["pending"]["issued"]!=meta["seconds"]:
                expected_names.add("at_issue")
            if set(f.keys())!=expected_names:
                raise ValueError("unexpected state channel")
            for attr in ("version","internal","sequence","seconds"):
                setattr(life,attr,meta[attr])
            life.state = f.get_tensor("live").clone()
            life.marks = tuple(Mark(**x) for x in meta["marks"])
            life.recent = tuple(meta["recent"])
            life.pending = Request(**meta["pending"]) if meta["pending"] is not None else None
            if life.pending:
                life.at_issue = f.get_tensor("at_issue").clone() if "at_issue" in expected_names else life.state.clone()
            life.archive = tuple(Episode(r["cause"],r["version"],r["seconds"],
                                  tuple(Mark(**x) for x in r["marks"]),f.get_tensor(f"episode_{i}").clone())
                                 for i,r in enumerate(meta["archive"]))
        life.validate()
        return life
