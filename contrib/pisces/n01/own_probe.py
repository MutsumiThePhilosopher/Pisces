"""Choose a new file search by imagining outcomes from earlier text alone.

This actor has no suggested tests, engine names, future queries or file I/O.
Only a bounded, plain relative search can leave this module.
"""
from dataclasses import dataclass
import math
from random import Random

import torch

from .discovery import Belief, Experience, gain
from .discovery_tools import Probe


@dataclass(frozen=True)
class Question:
    prior: torch.Tensor
    explanations: tuple
    bits: float


@dataclass(frozen=True)
class Trial:
    request: Probe
    forecasts: torch.Tensor
    opinions: tuple
    value: float


def discrepancy(previous,recent,forecasts,rate=.18):
    if (not previous or not recent or forecasts.ndim!=2 or len(forecasts)!=len(previous)+len(recent)
            or any(type(x) is not bool for x in (*previous,*recent))):
        raise ValueError("missing or misaligned history")
    state = Belief(forecasts.size(1),drift=rate)
    for j,(p,observed) in enumerate(zip(forecasts[:len(previous)],previous,strict=True)):
        state.observe(Experience(1+j,p,observed))
    state.uncertain()
    for j,(p,observed) in enumerate(zip(forecasts[len(previous):],recent,strict=True)):
        chance = float(state.mass@p)
        bits = -math.log2(chance if observed else 1.-chance)
        state.observe(Experience(len(previous)+1+j,p,observed))
    values = state.mass
    if bits<1.5 or values[-1]>=values[:-1].max():
        return None
    a,b = torch.topk(values[:-1],2).indices.tolist()
    if values[b]<.035:
        return None
    return Question(values,(a,b),bits)


def joins(a,b):
    # Cross two naturally occurring text chunks at shared punctuation.
    # Preserve the two donors, including the part before the separator.
    for i,x in enumerate(a):
        if x.isalnum() or i==len(a)-1:
            continue
        for j,y in enumerate(b):
            if x==y and j<len(b)-1:
                yield a[:i+1]+b[j+1:]


def compose(history,rng,limit=64):
    if not 1<=limit<=128 or not 2<=len(history)<=32 or any(type(p) is not Probe for p in history):
        raise ValueError("bounded examples first")
    used = {p.target for p in history}
    proposals = {}
    for first in history:
        for second in history:
            if first==second:
                continue
            for name in joins(first.target,second.target):
                if name in used or len(name)>64:
                    continue
                for pair in (first,second):
                    try:
                        task = Probe(name,pair.expression)
                    except ValueError:
                        continue
                    proposals[task] = None
    return rng.sample(list(proposals),min(limit,len(proposals)))


def rank(question,inputs,predict,seed):
    if not inputs:
        return dict(top=None,any=None,contrast=None),0
    forecasts = predict(inputs)
    if len(forecasts)!=len(inputs) or forecasts.size(1)!=len(question.prior):
        raise ValueError("unmatched prediction")
    _,info,_ = gain(question.prior,forecasts)
    a,b = question.explanations
    gap = (forecasts[:,a]-forecasts[:,b]).abs()
    merit = gap*info
    candidates = []
    for probe,prediction,value in zip(inputs,forecasts,merit,strict=True):
        opinions = (bool(prediction[a]>.5),bool(prediction[b]>.5))
        candidates.append(Trial(probe,prediction,opinions,float(value)))
    rng = Random(seed)
    subset = [x for x in candidates if x.opinions[0]!=x.opinions[1]]
    pick = rng.choice(candidates)
    return dict(top=max(subset or candidates,key=lambda x:x.value),any=pick,
                contrast=rng.choice(subset) if subset else pick),len(subset)


def imagine(history,question,predict,seed):
    candidates = compose(history,Random(seed))
    selected,n = rank(question,candidates,predict,seed+21)
    return selected,len(candidates),n


def revise(question,proposal,received):
    if proposal is None and received is None:
        return question.prior.clone()
    if type(received) is not bool or type(proposal) is not Trial:
        raise ValueError("a real response to this trial is required")
    row = proposal.forecasts
    weight = question.prior*(row if received else 1.-row)
    return weight/weight.sum()
