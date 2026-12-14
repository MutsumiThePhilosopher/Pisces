"""T2 complete offline trials. Training and development use frozen semantic encodings.

The UI is deliberately idealized: a requested detail is already scoped to the
chosen calendar view. It may fail, show the previously synchronized entry or
return its actual content. No OCR, navigation or sender search is credited.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .consult import Experience,Observed,perceive,revise
from .event_fit import projected
from .service import Route,Status


@dataclass
class Input:
    context: torch.Tensor
    view: Observed


@dataclass
class Consequence:
    status: torch.Tensor
    elapsed: torch.Tensor
    proposed: torch.Tensor
    answer: torch.Tensor
    pages: torch.Tensor
    action: torch.Tensor
    receipt_score: torch.Tensor
    revised: torch.Tensor
    switched: torch.Tensor
    opened: torch.Tensor


@dataclass
class Teacher:
    correct: torch.Tensor
    pages: torch.Tensor
    missing: torch.Tensor
    interrupted: torch.Tensor


def judgments(model,z):
    pages = model.predict(z)
    action = model.policy(torch.cat((z,pages.sigmoid()),-1)).argmax(-1)
    return model.word(z).argmax(-1),pages.sigmoid(),action


def combine(rows):
    return torch.cat([row.context for row in rows]),Observed(
        *(torch.cat(xs) for xs in zip(*(row.view for row in rows))))


class Decoder:
    def __init__(self,model,features):
        if model.training or any(x.requires_grad for x in model.parameters()):
            raise ValueError("frozen resolver required")
        self.model = model
        self.index = features.index
        self.obs,self.queries = projected(model,features)

    @torch.no_grad()
    def encode(self,windows,meters):
        """No scene, case, role, hidden labels, future return or service parameters."""
        n = len(windows)
        if n!=len(meters) or n==0:
            raise ValueError("empty or misaligned views")
        mem = self.model.memory
        ids = torch.full((n,mem.c.slots),-1,dtype=torch.long)
        dt = torch.zeros_like(ids)
        for i,item in enumerate(windows):
            size = len(item.events)
            if not 1<=size<=mem.c.slots:
                raise ValueError("bad view size")
            ids[i,-size:] = torch.tensor([self.index[line] for line,_ in item.events])
            dt[i,-size:] = torch.tensor([gap for _,gap in item.events])
        state = mem.packed(self.obs[ids.clamp_min(0)],dt,ids>=0)
        state = mem.age(state,torch.tensor([v.end_delay for v in windows]))
        questions = self.queries[[self.index[v.question] for v in windows]][:,None]
        gaps = torch.tensor([v.uncovered for v in windows])
        z,view = perceive(self.model,state,questions,gaps,meters)
        return Input(z,view)

    def receive(self,cases,chunk=128):
        windows = [x.window for x in cases]
        meters = [x.meter for x in cases]
        rows = [self.encode(windows[i:i+chunk],meters[i:i+chunk]) for i in range(0,len(cases),chunk)]
        return Input(*combine(rows))

    def read_return(self,texts):
        """One visible message. A single occupied slot has unit attention."""
        ids = [self.index[s] for s in texts]
        return self.model.values(self.obs[ids,-self.model.c.rank:])

    @torch.no_grad()
    def execute(self,cases,context,route,permission):
        """Model parameters cannot change during a branch; route was fixed earlier."""
        if (len(cases)!=len(context) or route.shape!=(len(cases),) or permission.shape!=route.shape
                or permission.dtype!=torch.bool or route.dtype!=torch.long or
                ((route<0)|(route>2)).any()):
            raise ValueError("bad action packet")
        replies = [case.execute(Route(r)) for case,r in zip(cases,route.tolist(),strict=True)]
        status = torch.tensor([item.status for item in replies],dtype=torch.long)
        elapsed = torch.tensor([item.elapsed for item in replies])
        valid = status==Status.RETURNED
        proposal = context.clone()
        if valid.any():
            texts = [item.text for item in replies if item.status==Status.RETURNED]
            proposal[valid] = self.read_return(texts)
        _,_,old = judgments(self.model,context)
        _,_,new = judgments(self.model,proposal)
        revised,switched = revise(context,proposal,status,new!=old,permission)
        answer,pages,action = judgments(self.model,revised)
        effects = [case.open_page(i) for case,i in zip(cases,action.tolist(),strict=True)]
        succeeded = torch.tensor([ok for _,ok in effects],dtype=torch.bool)
        opened = torch.tensor([reply["opened"] for reply,_ in effects])
        return Consequence(status,elapsed,new,answer,pages,action,succeeded,revised,switched,opened)


def supervise(cases):
    """Only for auditing and for completed reference experiences."""
    answers,rows,missing,interrupt = [],[],[],[]
    for case in cases:
        results = [case.open_page(i) for i in range(8)]
        possible = [i for i,(_,ok) in enumerate(results) if ok]
        if len(possible)!=1:
            raise ValueError("calendar ambiguity")
        answers.append(possible[0])
        rows.append([e["rows"] for e,_ in results[:-1]])
        missing.append(case.unavailable_source())
        interrupt.append(bool(case.window.uncovered))
    return Teacher(torch.tensor(answers),torch.tensor(rows,dtype=torch.bool),torch.tensor(missing),
                   torch.tensor(interrupt))


def intervene(decoder,cases,observed):
    """Fork both routes for reference data or *after* evaluation choices are sealed."""
    n = len(cases)
    def begin(a):
        return decoder.execute(cases,observed.context,torch.full((n,),a,dtype=torch.long),
                               torch.ones(n,dtype=torch.bool))
    old,left,right = [begin(i) for i in range(3)]
    def both(key):
        return torch.stack([getattr(side,key) for side in (left,right)],1)
    return Experience(old.receipt_score,both("status"),both("elapsed"),
                      both("proposed")!=old.action[:,None],both("receipt_score"))
