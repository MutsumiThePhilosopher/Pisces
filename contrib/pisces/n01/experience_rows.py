"""One streaming encoder for committed history, licensed replay and daily use."""
from dataclasses import dataclass,asdict

import torch

from . import activities as a
from .experience_state import (SCENE,WINDOW,Batch,Sight,action,changes,evidence,occurrence)
from .daily_adapter import SEGMENTS,WIDTH,decode_write,encode_write


@dataclass
class Event:
    seq: int
    uid: str
    at: int
    role: str
    activity: str|None
    origin: str|None = None
    command: str|None = None
    status: str|None = None
    begun: int|None = None
    ended: int|None = None
    frame: Sight|None = None
    pending: bool = False
    arguments: dict|None = None
    refs: tuple = ()
    revision: str|None = None

    def alternative(self):
        return action(self.command,self.arguments,references=self.refs,
                      permitted=True,available=not self.pending)


def group(rows):
    return Batch(*(torch.cat(pieces,0) for pieces in zip(*rows,strict=True)))


def store_code(x):
    return decode_write(encode_write(x)).bfloat16()


class Encoder:
    def __init__(self):
        self.past = []
        self.items = None
        self.last = 0
        self.owner = None
        self.open = {}

    def history(self):
        return dict(past=[asdict(s) for s in self.past],last=self.last,owner=self.owner,
                    open=self.open)

    def recover(self,h,items):
        self.past = [Sight(**v) for v in h["past"]]
        self.last,self.owner,self.open = h["last"],h["owner"],dict(h["open"])
        self.items = items

    def observe(self,seq,when,scene,sensed,body,fields):
        frame = Sight.bind(scene,sensed)
        previous = self.items["field"] if self.items else None
        item = dict(fields,change=changes(scene,fields["field"],previous),
                    evidence=torch.tensor(evidence(frame,sensed["summary"],body,self.past)))
        self.items = item
        self.past = (self.past+[frame])[-WINDOW:]
        event = Event(seq,frame.uid,when,SCENE,self.owner,frame=frame,pending=bool(self.open))
        return self.encode(event,{},action(),None)

    def accept(self,seq,when,uid,role,x,content=None,revision=None):
        if role==a.REPORT:
            prior = self.open.pop(x["order"],{})
            event = Event(seq,uid,when,role,prior.get("activity"),origin=x["order"],
                          command=x["tool"],status=x["status"],begun=x.get("actual_start"),
                          ended=x.get("actual_end"),arguments=prior.get("arguments",{}),
                          refs=tuple(prior.get("refs",())))
            # Only the actual device report is an outcome. Its authored
            # antecedent is a conditional action, including on unknown status.
            cond = event.alternative()
        elif role in (a.ACTOR,a.INNER):
            req = x["request"]
            if x.get("activity"):
                self.owner = x["activity"]
            event = Event(seq,uid,when,role,self.owner,origin=x.get("turn"),
                          command=req.get("tool"),arguments=req.get("args"),
                          refs=tuple(x.get("refs",())),pending=bool(self.open),revision=revision)
            cond = event.alternative() if role==a.ACTOR else action()
            if role==a.ACTOR:
                self.open[uid] = dict(activity=self.owner,arguments=event.arguments,refs=event.refs)
        else:
            raise ValueError("unsupported state transition")
        if self.items is None:
            return None
        return self.encode(event,x,cond,content)

    def encode(self,event,body,cond,content):
        at = event.at/1.e6
        tags = occurrence(event.role,body,at,self.last,event.pending)
        self.last = at
        if content is None:
            hidden = torch.zeros(SEGMENTS+1,WIDTH,dtype=torch.bfloat16)
        else:
            hidden = content.bfloat16()
            if hidden.shape!=(SEGMENTS+1,WIDTH) or not hidden.isfinite().all():
                raise ValueError("mismatched activation")
        inputs = Batch(**{k:v[None] for k,v in self.items.items()},
                     source=torch.tensor([tags]),intervention=torch.tensor([cond]),
                     content=hidden[None],known=torch.tensor([content is not None]))
        return event,inputs


def stream(trace,bank=None,*,limit=None,skip=(),encoder=None):
    if bank is not None:
        bank.validate(trace)
    enc = Encoder() if encoder is None else encoder
    for e in trace.events:
        n = e["seq"]
        if limit is not None and n>limit:
            break
        x,k,src = e["value"],e["uid"],e["source"]
        if src=="sensory-inference/1":
            uid = x["uid"]
            name = "scene:"+uid
            if name not in trace.loc:
                continue
            j = trace.loc[name]
            fields = {key:v[j] for key,v in trace.tensors.items()}
            seen = trace.index[uid]["value"]
            actual = trace.index["vitals:"+uid]["value"]["measurements"]
            item = enc.observe(n,e["when"],trace.scenes[j],seen,actual,fields)
        elif src in (a.REPORT,a.ACTOR,a.INNER):
            # Actual generated representations have priority. Old records
            # only have retrospective frozen activations of the accepted
            # text. Never substitute a later restatement for missing data.
            content = revision = None
            if src!=a.REPORT and k not in skip and x.get("kind")!="no_change":
                if x.get("semantic"):
                    content = decode_write(x["semantic"]["write"])
                    revision = x["semantic"]["version"]
                elif bank and k in bank.index:
                    content = store_code(bank.values["content"][bank.index[k]])
                    revision = "archival/"+bank.meta["revision"]
            item = enc.accept(n,e["when"],k,src,x,content,revision)
        else:
            continue
        if item:
            yield item


def examples(trace,bank,*,limit=None,skip=(),encoder=None):
    events,batches = zip(*stream(trace,bank,limit=limit,skip=skip,encoder=encoder),strict=True)
    return events,group(batches)


def compare(events):
    """Associate actual replies and background pairs from a single forward scan.

    The event at index i can be used only if its successor was acquired
    after the read and the whole matching interval is covered. Censor late
    deliveries or an intervening operation, even when its status is unknown.
    """
    prev = None
    actuated = []
    seen = {}
    for i,event in enumerate(events):
        if event.role==a.ACTOR:
            if prev is not None and not events[prev].frame.recorded:
                seen[event.uid] = i
                actuated.append(i)
        elif event.role==a.REPORT:
            if event.origin not in seen:
                continue
            j = seen[event.origin]
            if event.status in ("confirmed","failed") and event.begun and event.ended:
                yield ("device",j,i,float(event.status=="confirmed"))
                if event.status=="confirmed":
                    yield ("time",j,i,(event.ended-event.begun)/1.e6)
        elif event.role==SCENE:
            if prev is not None:
                before = events[prev]
                ok = (event.frame.match(before.frame) and
                      8.<=event.frame.time-before.at/1.e6<=12.)
                if ok and not (before.pending or actuated):
                    yield ("passive",prev,i,event.frame.compare(before.frame))
                if ok and len(actuated)==1 and not before.pending:
                    j = actuated[0]
                    result = next((x for x in events[j+1:i] if x.role==a.REPORT and
                                   x.origin==events[j].uid),None)
                    if (result and result.status=="confirmed" and result.begun and result.ended
                            and 0<event.frame.time-result.ended/1.e6
                            and 8.<=event.frame.time-events[j].at/1.e6<=12.):
                        yield ("follow",j,i,event.frame.compare(before.frame))
            prev = i
            actuated = []
