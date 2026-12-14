"""Cued retrieval of past decisions, distinct from current beliefs and hypothetical outcomes.

The online record holds the decision-time carry, the link that was really
opened and the returned vector. It does not keep the previous answers or
the inputs in text. Labels are retained only in the independent evaluator.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn


class Traces(NamedTuple):
    before: torch.Tensor
    acted_on: torch.Tensor
    actual: torch.Tensor

    @property
    def bytes_per_record(self):
        # Leading dimensions can include both archive index and entry index.
        leading = self.before.shape[:-2]
        if self.acted_on.shape!=leading or self.actual.shape!=leading+(self.before.size(-1)-2,):
            raise ValueError("inconsistent archive")
        return (self.before.size(-2)*self.before.size(-1)*self.before.element_size()+
                self.acted_on.element_size()+self.actual.size(-1)*self.actual.element_size())

    def pick(self,indices):
        return Traces(*(x[indices] for x in self))

    def after(self):
        # Episodes for this probe are local instantaneous detail reads.
        # Longer waits require the corresponding issue-to-return interval.
        last = torch.cat([self.actual,torch.zeros_like(self.actual[...,:1]),
                          torch.ones_like(self.actual[...,:1])],-1)
        return torch.cat([self.before[...,1:,:],last.unsqueeze(-2)],-2)


def capture(life,ticket,mark,vector):
    """Settle an instantaneous observation and keep the two versions together."""
    if not life.allowed(ticket) or ticket.issued!=life.seconds:
        raise ValueError("not the active live request")
    if life.settle(ticket,"received",0.,mark,vector)!="received":
        return None
    prior = life.recall()
    if (prior.version!=ticket.version or prior.version+1!=life.version or prior.cause!="received" or
            life.marks[-1].source!="receipt" or life.seconds!=ticket.issued or prior.seconds!=ticket.issued):
        raise ValueError("not a synchronous received observation")
    index = next(i for i,m in enumerate(prior.marks) if m.event==ticket.target)
    slot = index+life.memory.c.slots-len(prior.marks)
    traces = Traces(prior.state,torch.tensor([slot]),life.state[:,-1,:-2].clone())
    if not torch.equal(traces.after(),life.state):
        raise ValueError("incomplete trace")
    return traces


def features(resolver,traces,query):
    """Similarity between a new cue and each retained experience.

    All names stay embedded. Compare the acted-on entry and actual response
    separately. An unrelated cue has an explicit 'nothing relevant' option.
    """
    n,count,s,d = traces.before.shape
    if query.shape!=(n,d-2) or traces.acted_on.shape!=(n,count) or traces.actual.shape!=(n,count,d-2):
        raise ValueError("bad autobiographical query")
    if traces.acted_on.dtype!=torch.long or ((traces.acted_on<0)|(traces.acted_on>=s)).any():
        raise ValueError("invalid action index")
    target = traces.acted_on[:,:,None,None].expand(-1,-1,1,d)
    original = traces.before.gather(2,target).squeeze(2)
    if not (original[:,:,-1]==1).all():
        raise ValueError("episode did not act on a live entry")
    x,_ = resolver.unpack(original[:,:,:-2])
    y,_ = resolver.unpack(traces.actual)
    seek,_ = resolver.unpack(query)
    def similarity(keys):
        return (keys*seek[:,None]).sum(-1)*resolver.c.sketch**.5
    return torch.cat((similarity(x),similarity(y)),2)


class Association(nn.Module):
    def __init__(self,channels,width=24):
        super().__init__()
        self.match = nn.Sequential(nn.Linear(channels*2,width),nn.SiLU(),nn.Linear(width,1))

    def forward(self,x):
        # Reordering the archive cannot change the relevance of its contents.
        matches = self.match(x).squeeze(-1)
        return torch.cat([matches,torch.zeros_like(matches[:,:1])],-1)


@dataclass(frozen=True)
class Recall:
    slot: torch.Tensor
    present: torch.Tensor
    prior: torch.Tensor
    revised: torch.Tensor


def recall(view,decisions):
    n,k,s,d = view.before.shape
    if k<1 or decisions.dtype!=torch.long or decisions.shape!=(n,) or ((decisions<0)|(decisions>k)).any():
        raise ValueError("not a valid memory address")
    seen = decisions!=k
    rows = torch.arange(n),decisions.clamp_max(k-1)
    filtered = view.pick(rows)
    mask = seen[:,None,None]
    return Recall(decisions,seen,filtered.before.masked_fill(~mask,0),filtered.after().masked_fill(~mask,0))
