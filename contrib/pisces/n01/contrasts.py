"""Normalize a retrospective cue relative to surrounding experiences.

A raw similarity can be high for a generic turn of phrase. The reference
distribution is constructed solely from visible evidence already in the
same archive. No person, activity or time labels are available here.
"""
import torch

from .chronicle import features


def contrast(resolver,traces,query):
    raw = features(resolver,traces,query)
    n,k,s,_ = traces.before.shape
    x,_ = resolver.unpack(traces.before[...,:-2])
    y,_ = resolver.unpack(query)
    sim = (x*y[:,None,None]).sum(-1)*resolver.c.sketch**.5
    # Archived scene contexts are deliberately used before their results.
    valid = traces.before[..., -1:].bool()
    cells = valid.float().sum((1,2)).clamp_min(1.)
    mean = (sim*valid).sum((1,2))/cells
    var = ((sim-mean[:,None,None]).square()*valid).sum((1,2))/cells
    left,right = raw.chunk(2,-1)
    def normalize(value):
        return (value-mean[:,None])/(var[:,None]+.16).sqrt()
    return torch.cat((normalize(left),normalize(right)),dim=-1)


def candidates(resolver,traces,query):
    raw = features(resolver,traces,query)
    nearby = contrast(resolver,traces,query)
    # Combining channels after averaging is a control with a fixed threshold.
    # A separate model can learn which signals to combine from examples.
    def stack(a,b):
        x,y = a.chunk(2,-1)
        u,v = b.chunk(2,-1)
        return torch.cat((x,u,y,v),-1)
    return {"raw":raw,"contrast":nearby,"combined":stack(raw,nearby)}


def select(net,resolver,history,query,mode):
    if mode not in ("raw","contrast","combined"):
        raise ValueError("unknown reader")
    evidence = candidates(resolver,history,query)[mode]
    return net(evidence).argmax(1)
