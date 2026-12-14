"""Value of a second experiment after the first real outcome.

There is no current engine, supplied list of queries, answer key or
future task in this module. Forecasts are frozen. A single additional
question may be proposed, and 'stop' is always available.
"""
from dataclasses import dataclass
from random import Random

import torch
from torch import nn

from .discovery import alternatives,entropy,gain
from .own_probe import Trial,compose,discrepancy,revise


@dataclass(frozen=True)
class Search:
    belief: object
    first: Trial
    others: tuple
    forecasts: torch.Tensor
    considered: int


@dataclass(frozen=True)
class Remaining:
    current: torch.Tensor
    probes: tuple
    forecasts: torch.Tensor
    signals: torch.Tensor
    measures: torch.Tensor

    def conclude(self,index,outcome):
        if index is None and outcome is None:
            return self.current.clone()
        if type(index) is not int or not 0<=index<len(self.probes) or type(outcome) is not bool:
            raise ValueError("a real answer to the current proposal is required")
        _,yes,no = alternatives(self.current,self.forecasts[index:index+1])
        return (yes if outcome else no)[0]


def initial(history,older,latest,predict,seed):
    if len(history)!=len(older)+len(latest):
        raise ValueError("incomplete visible history")
    problem = discrepancy(older,latest,predict(history))
    if problem is None:
        return None
    probes = compose(history,Random(seed))
    if not probes:
        return None
    forecast = predict(probes)
    p,info,_ = gain(problem.prior,forecast)
    a,b = problem.explanations
    contrast = (forecast[:,a]>.5)!=(forecast[:,b]>.5)
    merit = (forecast[:,a]-forecast[:,b]).abs()*info
    if contrast.any():
        merit = merit.masked_fill(~contrast,-1)
    i = int(merit.argmax())
    picked = Trial(probes[i],forecast[i],(bool(forecast[i,a]>.5),bool(forecast[i,b]>.5)),float(merit[i]))
    # A second observation must concern another file, even when two
    # search patterns would get different answers for a single file.
    rest = [k for k,item in enumerate(probes) if item.target!=picked.request.target]
    return Search(problem,picked,tuple(probes[j] for j in rest),forecast[rest],len(probes))


def signals(search,received):
    first = search.first
    before = search.belief.prior
    post = revise(search.belief,first,received)
    x = search.forecasts
    if len(x)!=len(search.others) or any(t.target==first.request.target for t in search.others):
        raise ValueError("duplicate or unmatched proposal")
    previous = first.forecasts if received else 1.-first.forecasts
    surprise = -(before@previous).log2()
    _,yes,no = alternatives(post,x)
    chance,bits,benefit = gain(post,x)
    # Both possible outcomes are predictions and never enter the posterior
    # before the requested experiment. The axes are historical experiences.
    scalar = torch.stack((chance,entropy(chance),bits,benefit*10.,
                          (yes-post).abs().sum(1),(no-post).abs().sum(1),
                          (x@before-chance).abs(),(1.-post.max()).expand(len(x)),
                          surprise.expand(len(x))/8.),1)
    fixed = torch.cat((before,post,previous)).expand(len(x),-1)
    row = torch.cat((fixed,x,yes,no,scalar),1)
    return Remaining(post,search.others,x,row,torch.stack([bits,benefit],1))


class Value(nn.Module):
    """Small shared regression on improvements in future tasks and forecasts."""

    def __init__(self,width,hidden=48):
        super().__init__()
        self.regression = nn.Sequential(nn.Linear(width,hidden),nn.SiLU(),
                                        nn.Dropout(.12),nn.Linear(hidden,hidden),
                                        nn.SiLU(),nn.Linear(hidden,2))

    def forward(self,x):
        return self.regression(x)


def propose(model,remaining,seed,price):
    if not 0<=price<=1:
        raise ValueError("unsupported price")
    if not len(remaining.probes):
        return {k:None for k in ("random","information","spread","learned","selective")},0.
    values = model(remaining.signals)[:,0]
    if not torch.isfinite(values).all():
        raise ValueError("invalid candidate value")
    best = int(values.argmax())
    a,b = remaining.measures.argmax(0).tolist()
    peak = float(values[best])
    return dict(random=Random(seed+704).randrange(len(values)),information=a,spread=b,
                learned=best,selective=best if peak>price else None),peak
