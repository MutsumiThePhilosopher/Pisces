"""Spend at most one observation on a self-proposed contrast, or decline it."""
from dataclasses import dataclass
from random import Random

import torch


@dataclass(frozen=True)
class Request:
    index: int
    predictions: tuple


def check(p):
    if (p.ndim!=2 or p.size(1)!=2 or len(p)>12 or
            not torch.isfinite(p).all() or not ((0<=p)&(p<=1)).all()):
        raise ValueError("two hypotheses per candidate")


def preferred(p,agreement=None):
    check(p)
    guesses = p>.5
    contrast = guesses[:,0]!=guesses[:,1]
    if agreement is not None:
        a,b = agreement
        for other in (a,b):
            check(other)
            if other.shape!=p.shape:
                raise ValueError("unpaired alternatives")
            contrast &= ((other>.5)==guesses).all(1)
    if not contrast.any():
        return None
    margin = (p[:,0]-p[:,1]).abs()
    top = int(margin.masked_fill(~contrast,-1.).argmax())
    return Request(top,tuple(guesses[top].tolist()))


def offers(first,second,seed,*,language=None):
    check(first)
    check(second)
    if first.shape!=second.shape:
        raise ValueError("unmatched comparison")
    panels = dict(first=first,second=second)
    if language is not None:
        if set(language)!={"small","large"}:
            raise ValueError("both independent forecasts required")
        panels.update(language)
    if any(p.shape!=first.shape for p in panels.values()):
        raise ValueError("duplicate or missing pair")
    plans = {"quiet":None,"random":None}
    if len(first):
        i = Random(seed).randrange(len(first))
        plans["random"] = Request(i,tuple((first[i]>.5).tolist()))
    for key,pair in panels.items():
        plans[key] = preferred(pair)
    other = panels.get("large",second)
    blend = (first+other)/2
    plans["mean"] = preferred(blend)
    plans["consensus"] = preferred(blend,(first,other))
    return plans,dict(**panels,mean=blend)
