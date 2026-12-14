"""A bounded internal update over linked appointments.

The internal learner sees only a tensor of anchors, direct references and
relation identifiers. It has no built-in date arithmetic. Its outputs use
the frozen resolver's vocabulary, page prediction and action policy. Only
working rows change during a reasoning step.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Inputs(NamedTuple):
    anchors: torch.Tensor
    observed: torch.Tensor
    predecessors: torch.Tensor
    links: torch.Tensor

    def subset(self,ids):
        return Inputs(*(x[ids] for x in self))

    def validate(self,relations):
        b,s,h = self.anchors.shape
        if (self.observed.dtype!=torch.bool or self.predecessors.dtype!=torch.long or
                self.links.dtype!=torch.long or not torch.isfinite(self.anchors).all() or
                any(x.shape!=(b,s) for x in self[1:]) or self.anchors[~self.observed].any() or
                (self.predecessors<0).any() or (self.predecessors>=s).any() or
                (self.links<0).any() or (self.links>=relations).any()):
            raise ValueError("bad internal graph")


@dataclass(frozen=True)
class Clock:
    seconds: float
    events: int
    internal: int = 0

    def advance(self):
        return Clock(self.seconds,self.events,self.internal+1)


class State(NamedTuple):
    working: torch.Tensor
    clock: Clock


class Guess(NamedTuple):
    word: torch.Tensor
    pages: torch.Tensor
    action: torch.Tensor
    confidence: torch.Tensor


def decode(resolver,z):
    word = resolver.word(z)
    pages = resolver.predict(z)
    action = resolver.policy(torch.cat((z,pages.sigmoid()),-1))
    return word,pages,action


class Iteration(nn.Module):
    def __init__(self,hidden,relations=5):
        super().__init__()
        self.relations = relations
        self.hidden = hidden
        self.pending = nn.Parameter(torch.zeros(hidden))
        self.transform = nn.Parameter(torch.randn(relations,hidden,hidden)*hidden**-.5)
        self.bias = nn.Parameter(torch.zeros(relations,hidden))
        self.normalize = nn.LayerNorm(hidden)
        self.validity = nn.Sequential(nn.Linear(hidden,32),nn.SiLU(),nn.Linear(32,1))

    def start(self,inputs,clock):
        inputs.validate(self.relations)
        if clock.internal!=0 or clock.seconds<0 or clock.events<0:
            raise ValueError("bad initial timing")
        state = torch.where(inputs.observed[:,:,None],inputs.anchors,self.pending)
        return State(state,clock)

    def core(self,inputs,work):
        b,s,h = work.shape
        parent = work.gather(1,inputs.predecessors[:,:,None].expand(-1,-1,h))
        # Use a single contraction across relation types. No ordering,
        # arithmetic, source index or task label is supplied to an operator.
        bank = torch.einsum("bsh,rhd->bsrd",parent,self.transform)+self.bias
        updated = bank.gather(2,inputs.links[:,:,None,None].expand(-1,-1,1,h)).squeeze(2)
        return torch.where(inputs.observed[:,:,None],inputs.anchors,self.normalize(updated))

    def step(self,inputs,prior):
        return State(self.core(inputs,prior.working),prior.clock.advance())

    def read(self,resolver,work):
        return Guess(*decode(resolver,work),self.validity(work.detach()).squeeze(-1))

    def forward(self,resolver,inputs,steps,clock=Clock(0.,0),*,restart=False):
        if type(steps)!=int or not 0<=steps<=32:
            raise ValueError("unsupported depth")
        initial = self.start(inputs,clock)
        state = initial
        for _ in range(steps):
            source = State(initial.working,state.clock) if restart else state
            state = self.step(inputs,source)
        return self.read(resolver,state.working),state

    def adaptive(self,resolver,inputs,desired,threshold=.90,limit=8):
        # One requested row per background. Completed backgrounds actually
        # leave the batch. No access to the true dependency depth.
        if not 0<=threshold<=1 or not 0<=limit<=32 or desired.shape!=inputs.observed.shape[:1]:
            raise ValueError("invalid stopping budget")
        active = torch.arange(len(desired))
        used = torch.zeros_like(desired)
        work = self.start(inputs,Clock(0.,0)).working
        finished = torch.empty_like(work[:,0])
        evaluations = 0
        for i in range(limit+1):
            probe = work[torch.arange(len(active)),desired[active]]
            confident = self.validity(probe).squeeze(1).sigmoid()>=threshold
            done = confident if i<limit else torch.ones_like(confident)
            finished[active[done]] = probe[done]
            used[active[done]] = i
            active = active[~done]
            if not len(active):
                break
            evaluations += len(active)
            work = self.core(inputs.subset(active),work[~done])
        if evaluations!=int(used.sum()):
            raise ValueError("inconsistent compute count")
        return self.read(resolver,finished),used


def labels(guess,target):
    actual = F.one_hot(target,guess.word.size(-1))[...,:-1]
    return ((guess.word.argmax(-1)==target)&(guess.action.argmax(-1)==target)&
            ((guess.pages>0)==actual.bool()).all(-1))


def learning(guess,target):
    known = labels(guess,target)
    n = guess.word.size(-1)
    page_target = F.one_hot(target,n)[...,:-1].float()
    return torch.stack((F.cross_entropy(guess.word.flatten(0,1),target.flatten()),
                        F.binary_cross_entropy_with_logits(guess.pages,page_target),
                        F.cross_entropy(guess.action.flatten(0,1),target.flatten()),
                        F.binary_cross_entropy_with_logits(guess.confidence,known.float())))
