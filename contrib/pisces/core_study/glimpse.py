"""Spatial cues and shift-tolerant visual features, with differentiable temporal reads.

A research module. Entries are features of previously authorized visible
observations only. The tensor bank does not grant access to any real archive.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Glimpses(NamedTuple):
    entries: torch.Tensor       # [streams, capacity, key+value]
    occupied: torch.Tensor      # [streams, capacity], chronological


class Recall(NamedTuple):
    early: torch.Tensor
    average: torch.Tensor
    late: torch.Tensor
    weights: torch.Tensor       # [streams, 3, capacity]
    available: torch.Tensor     # stored entries exist, not a confidence judgment
    best: torch.Tensor          # largest cosine, zero when empty


class PatchCode(nn.Module):
    """The key is position sensitive. The value pools local shape responses."""

    def __init__(self, dim=64, kernel=13):
        super().__init__()
        if dim<1 or kernel<1 or not kernel%2:
            raise ValueError("positive size and odd kernel required")
        self.dim = dim
        self.key = nn.Linear(40*128,dim,bias=False)
        self.local = nn.Conv2d(1,dim,kernel,padding=kernel//2,bias=False)

    def forward(self, gray):
        if gray.ndim!=4 or gray.size(1)!=1:
            raise ValueError("expected a batch of single-channel images")
        small = F.adaptive_avg_pool2d(gray,(40,128)).flatten(1)
        k = self.key(small)
        v = F.relu(self.local(gray)).mean((2,3))
        return torch.cat([k,v],dim=-1)


class TemporalRead(nn.Module):
    """Read early and late matching evidence without a fixed time decay.

    If relevant entries have categorical weights p in time order, the last
    of n IID draws from p has CDF cumsum(p)**n. Its first difference gives
    exact weights, without sampling. Reverse time for the earliest draw.
    The average reader is retained as a control. None sees future evidence.
    """

    def __init__(self, dim=64, capacity=32, draws=4, scale=24.):
        super().__init__()
        if min(dim,capacity,draws)<1 or not isinstance(draws,int) or scale<=0:
            raise ValueError("positive sizes and temperature required")
        self.dim,self.capacity,self.draws,self.scale = dim,capacity,draws,scale

    def initial(self, exemplar):
        b = len(exemplar)
        return Glimpses(exemplar.new_zeros((b,self.capacity,2*self.dim)),
                        torch.zeros(b,self.capacity,dtype=torch.bool,device=exemplar.device))

    def append(self, bank, vector, observed):
        """Drop oldest only for streams that have a new observed entry."""
        if vector.shape!=(len(bank.entries),2*self.dim) or observed.shape!=(len(vector),):
            raise ValueError("one vector and mask per stream")
        clean = torch.where(observed[:,None],vector,0.)
        shifted = torch.cat([bank.entries[:,1:],clean[:,None]],1)
        used = torch.cat([bank.occupied[:,1:],observed[:,None]],1)
        return Glimpses(torch.where(observed[:,None,None],shifted,bank.entries),
                        torch.where(observed[:,None],used,bank.occupied))

    def _latest(self, p):
        cdf = p.cumsum(-1).pow(self.draws)
        return cdf - F.pad(cdf[:,:-1],(1,0))

    def forward(self, bank, cue):
        valid = bank.occupied
        known = valid.any(1)
        clean = torch.where(valid[:,:,None],bank.entries,0.)
        keys,values = clean.chunk(2,-1)
        acc = torch.float32 if keys.dtype in (torch.float16,torch.bfloat16) else keys.dtype
        sim = F.cosine_similarity(keys.to(acc),cue[:,None,:self.dim].to(acc),dim=-1)
        sim = sim.masked_fill(~valid,float("-inf"))
        safe = torch.where(known[:,None],sim,0.)
        p = (safe*self.scale).softmax(-1)*valid
        first = self._latest(p.flip(-1)).flip(-1)
        last = self._latest(p)
        weights = torch.stack([first,p,last],dim=1)
        # Use the actual support even for empty or partially filled batches.
        weights = weights*valid[:,None,:]
        weights = weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
        readings = weights.to(values) @ values
        return Recall(*readings.unbind(1),weights,known,safe.amax(1))
