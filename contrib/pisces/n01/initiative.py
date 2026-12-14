"""Learn where to look during an idle interval using only prior impressions.

No future requests, activity or speaker IDs, calendar lookup, episode labels
or explicit 'needs attention' markers enter the policy. Each hypothesis
belongs to a visible slot. Action -1 leaves everything untouched.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Signals(NamedTuple):
    impression: torch.Tensor
    similarity: torch.Tensor
    agreement: torch.Tensor
    permitted: torch.Tensor
    valid: torch.Tensor

    def subset(self,ids):
        return Signals(*(x[ids] for x in self))


class Prediction(NamedTuple):
    utility: torch.Tensor
    fresh: torch.Tensor

    def estimate(self):
        steps = torch.arange(-2,3,device=self.utility.device,dtype=self.utility.dtype)
        return (self.utility.softmax(-1)*steps).sum(-1)


def encode(model,state,permissions):
    keys,content = model.unpack(state[:,:,:-2])
    if (permissions.shape!=state.shape[:2] or permissions.dtype!=torch.bool or
            (permissions&~state[:,:,-1].bool()).any()):
        raise ValueError("permission granted to an empty slot")
    impressions = model.events(content)
    similarities = torch.einsum("bixd,bjxd->bijx",keys,keys)
    distribution = model.word(model.values(content)).softmax(-1)
    agreement = distribution@distribution.transpose(-2,-1)
    return Signals(impressions,similarities,agreement,permissions,state[:,:,-1].bool())


class Inquiry(nn.Module):
    """A value and observation model over unlabelled pairs of past impressions."""
    def __init__(self,width,channels,h=32):
        super().__init__()
        self.embed = nn.Sequential(nn.Dropout(.15),nn.Linear(width,h),nn.SiLU(),nn.LayerNorm(h))
        self.pair = nn.Sequential(nn.Linear(2*h+channels+2,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(h*3,h),nn.SiLU(),nn.Linear(h,6))

    def forward(self,signals,*,agreement=True,similarity=True,order=True):
        features,match,equal,allowed,valid = signals
        x = self.embed(features)
        n,s,h = x.shape
        if not similarity:
            match = torch.zeros_like(match)
        if not agreement:
            equal = torch.zeros_like(equal)
        axis = torch.arange(s,device=features.device)
        sign = (axis[None,:]-axis[:,None]).sign().to(features.dtype) if order else x.new_zeros((s,s))
        left = x[:,:,None].expand(-1,-1,s,-1)
        right = x[:,None,:].expand(-1,s,-1,-1)
        bias = sign[None,:,:,None].expand(n,-1,-1,-1)
        pair = self.pair(torch.cat((left,right,match,equal[:,:,:,None],bias),-1))
        consider = valid[:,None,:]&(~torch.eye(s,device=x.device,dtype=torch.bool)[None])
        evidence = pair*consider[:,:,:,None]
        pooled = evidence.sum(2)/(consider.sum(2,keepdim=True).float().clamp_min(1).sqrt())
        strongest = evidence.amax(2)
        scores = self.fuse(torch.cat((x,pooled,strongest),2))
        return Prediction(scores[:,:,:5],scores[:,:,5])


def choose(scores,allowed,fee):
    if (not torch.isfinite(scores).all() or scores.shape!=allowed.shape or allowed.dtype!=torch.bool or
            not torch.isfinite(torch.as_tensor(fee)).all() or (torch.as_tensor(fee)<0).any()):
        raise ValueError("invalid inquiry probabilities, permissions or fee")
    best,slot = scores.masked_fill(~allowed,-torch.inf).max(1)
    return torch.where(best>fee,slot,-torch.ones_like(slot))


def outcomes(pred,where,improvement,fresh):
    if (where<0).any():
        raise ValueError("need an actually inspected item")
    rows = torch.arange(len(where))
    gain = F.cross_entropy(pred.utility[rows,where],improvement+2)
    observation = F.binary_cross_entropy_with_logits(pred.fresh[rows,where],fresh.float())
    return gain+.2*observation
