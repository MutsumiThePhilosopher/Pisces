"""Causal alignment of real language episodes and later physical measurements."""
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass,replace

import torch
from torch.nn import functional as F

from . import activities as a
from .conjecture import digest
from .state_link import Layout


@dataclass(frozen=True)
class Binding:
    uid: str
    seq: int
    read_at: int
    scene: str
    state: str
    time: int
    payload: str
    passage: str
    refs: tuple
    later: int
    verified: int

    @property
    def seal(self):
        return digest(vars(self))


def covered(t,i):
    x = t.scenes[i]
    record = t.index.get(x["uid"].removeprefix("scene:"))
    if not record or record["value"]["recorded"]:
        return False
    data = record["value"]["summary"]
    return data.get("visual_covered",data.get("covered")) is True and not data.get("view_missing")


def align(trace,events,passages):
    """Choose the read time by the decision's actual start, never its finish.

    Later signals must have been captured after the committed statement.
    Unknown command outcomes are censored, not failures. Pixel transitions
    do not imply causation or attribution.
    """
    scene_seq = [s["seq"] for s in trace.scenes]
    bindings,indices,targets = [],[],[]
    for e,tag in zip(events,passages,strict=True):
        x = e["value"]
        seq = e["seq"]
        start = seq
        refs = tuple(e["parents"])
        if e["source"] in (a.INNER,a.ACTOR):
            turn = trace.index[x["turn"]]
            start = turn["seq"]
            if x["turn"] not in trace.work or not turn.get("scene"):
                raise ValueError("no observed world")
            i = trace.loc[turn["scene"]]
            refs = tuple(dict.fromkeys([x["turn"],*x.get("refs",[])]))
            if events and bindings and bindings[-1].seq>=start:
                raise ValueError("in-flight state needs a separate causal prefix")
        else:
            i = bisect_left(scene_seq,seq)-1
            if e["source"]!=a.REPORT or x["order"] not in trace.index:
                raise ValueError("unbound receipt")
            refs = (x["order"],)
        if i<0 or scene_seq[i]>=start or any(
                r in trace.index and trace.index[r]["seq"]>=start and r!=x.get("turn") for r in refs):
            raise ValueError("future input")
        indices.append(i)
        current = trace.scenes[i]
        # A sensor may have continued updating during generation. Compare
        # consecutive measurements around the write, not stale start pixels.
        j = bisect_left(scene_seq,seq)
        prior = j-1
        while j<len(scene_seq) and trace.scenes[j]["observed"]<=e["when"]:
            j += 1
        changed = delay = success = 0.
        later = verified = 0
        if (j<len(scene_seq) and not any(s["gap"] for s in trace.scenes[prior+1:j+1])
                and covered(trace,prior) and covered(trace,j)):
            nxt = trace.scenes[j]
            later = nxt["seq"]
            delay = (nxt["observed"]-e["when"])/1e6
            changed = float(nxt["field"]!=trace.scenes[prior]["field"])
        outcome = trace.results.get(e["uid"])
        if outcome and outcome["value"]["status"] in ("confirmed","failed"):
            result = outcome["value"]
            if (result["order"]!=e["uid"] or result["effect"]!=x["planned"]
                    or result["tool"]!=x["request"]["tool"] or outcome["seq"]<=seq):
                raise ValueError("receipt belongs to another request")
            verified = outcome["seq"]
            success = float(result["status"]=="confirmed")
        bindings.append(Binding(e["uid"],seq,start,current["uid"],current["state"],
                               e["when"],e["payload"],tag,refs,later,verified))
        targets.append([changed,delay,success])
    return bindings,torch.tensor(indices),torch.tensor(targets)


class TrainingView:
    def __init__(self,trace,bank):
        events = bank.validate(trace)
        self.bindings,index,self.targets = align(trace,events,bank.meta["passages"])
        self.world = {k:v[index] for k,v in trace.tensors.items()}
        self.bank = bank
        self.index = bank.index
        self.content = bank.values["content"]
        self.cue = bank.values["cue"]
        self.labels = bank.values["target"]
        self.trace = trace.header
        self.layout = Layout(self.content.size(-1),self.world["field"].size(-1),
                             self.world["slots"].size(-1),self.world["belief"].size(-1))

    def __len__(self):
        return len(self.bindings)

    def boundary(self,end):
        if not 0<end<=len(self):
            raise ValueError("invalid prefix")
        return self.bindings[end-1].seq

    def prefix(self,end):
        edge = self.boundary(end)
        visible = [replace(b,later=b.later if b.later<=edge else 0,
                           verified=b.verified if b.verified<=edge else 0).seal
                   for b in self.bindings[:end]]
        return digest([self.trace["revision"],self.trace["world"],visible])

    def current(self,model,lo=0,end=None,**kwargs):
        return model.project(**{k:v[lo:end] for k,v in self.world.items()},
                             content=self.content[lo:end],**kwargs)

    def eligible(self,lo,end,*,novel=False):
        cutoff = self.boundary(end)
        rows = torch.arange(lo,end)
        if novel:
            seen = {b.passage for b in self.bindings[:lo]}
            rows = torch.tensor([i for i in range(lo,end) if self.bindings[i].passage not in seen],
                                dtype=torch.long)
        # Multiple statements may share the very same next physical sample.
        counts = Counter(self.bindings[i].later for i in rows.tolist())
        weights = torch.zeros(len(self),3)
        for i in rows.tolist():
            b = self.bindings[i]
            if 0<b.later<=cutoff:
                weights[i,:2] = 1/counts[b.later]
            if 0<b.verified<=cutoff:
                weights[i,2] = 1
        return rows,weights

    def describe(self,lo,end):
        rows,w = self.eligible(lo,end)
        novel,_ = self.eligible(lo,end,novel=True)
        return dict(start=self.bindings[lo].seq,through=self.boundary(end),
                    entries=len(rows),unseen=len(novel),token_queries=int((self.labels[rows]>=0).sum()),
                    scenes=round(float(w[:,0].sum())),changed=round(float(w[:,0]@self.targets[:,0])),
                    receipts=int(w[:,2].sum()),confirmed=int(w[:,2]@self.targets[:,2]))


def predictive_loss(prediction,truth,weights):
    """Two binary log scores and a robust log-time error over covered outcomes."""
    outcomes = F.binary_cross_entropy_with_logits(prediction[:,[0,2]],truth[:,[0,2]],reduction="none")
    timing = F.smooth_l1_loss(prediction[:,1],truth[:,1].log1p(),reduction="none")
    terms = torch.stack((outcomes[:,0],timing,outcomes[:,1]),-1)
    return (terms*weights).sum(0)/weights.sum(0).clamp_min(1.)
