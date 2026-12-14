"""Learn which earlier observation to trust from pairwise competition.

The original semantic state and value heads stay frozen. The only learned
quantity is attention over earlier observations. Every comparison is
between available rows, with the same weights for every position. Missing
slots cannot vote. A later arrival can be irrelevant.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .slate import Report


class Rivals(nn.Module):
    def __init__(self, spec, heads=6, width=48):
        super().__init__()
        self.c = spec
        rank = spec.rank
        self.events = nn.Sequential(nn.LayerNorm(rank),nn.Linear(rank,width),nn.SiLU())
        self.questions = nn.Sequential(nn.LayerNorm(rank),nn.Linear(rank,width),nn.SiLU())
        self.links = nn.Sequential(nn.Linear(3*width+len(spec.channels),width),nn.SiLU(),
                                   nn.Dropout(.1),nn.Linear(width,1+3*heads))
        self.heads = heads

    def compare(self, signal, valid, age, *, temporal=True):
        base = signal[...,0]
        present = valid[:,None,:]
        # Each head predicts both its strength and its direction in
        # pairwise comparisons. A row does not inhibit itself.
        receiver,sender,direction = signal[...,1:].chunk(3,-1)
        rows = torch.arange(base.size(-1),device=base.device)
        distance = (rows[:,None]-rows[None,:]).to(signal.dtype)
        elapsed = age[:,None,:]-age[:,:,None]
        gap = elapsed.sign()*(elapsed.abs().log1p()/10).clamp_max(2.)
        when = distance.sign()[None]+.15*gap if temporal else torch.zeros_like(gap)
        # The i,j term is how much another memory j suppresses i.
        rivalry = (receiver[:,:,:,None]+sender[:,:,None,:]+
                   direction[:,:,:,None]*when[:,None,:,:,None])
        penalty = F.softplus(rivalry).mean(-1)
        mask = present[:,:,None,:] & (distance!=0)[None,None]
        weights = base-(penalty*mask).sum(-1)
        return weights.masked_fill(~present & present.any(-1,keepdim=True),-1.e4)

    def forward(self, frozen, state, queries, *, temporal=True, similarity=True, history=True):
        c = self.c
        if (state.ndim!=3 or queries.ndim!=3 or tuple(state.shape[1:])!=(c.slots,c.row)
                or len(state)!=len(queries) or queries.size(-1)!=c.row-2 or not queries.size(1)):
            raise ValueError("a bounded state and one or more independent queries")
        if not history:
            state = torch.zeros_like(state)
        present = state[:,:,-1].bool()
        keys,e = frozen.unpack(state[:,:,:-2])
        seek,q = frozen.unpack(queries)
        match = torch.einsum("bshd,bkhd->bksh",keys,seek)*c.sketch**.5
        if not similarity:
            match = torch.zeros_like(match)
        x = self.events(e)[:,None].expand(-1,q.size(1),-1,-1)
        y = self.questions(q)[:,:,None].expand_as(x)
        signal = self.links(torch.cat((x,y,x*y,match),-1))
        scores = self.compare(signal,present,state[:,:,-2],temporal=temporal)
        return consume(frozen,state,scores,match)


def consume(frozen,state,scores,match):
    present = state[:,:,-1].bool()
    _,values = frozen.unpack(state[:,:,:-2])
    latent = scores.softmax(-1)@(frozen.values(values)*present[:,:,None])
    prediction = frozen.predict(latent)
    policy = frozen.policy(torch.cat((latent,prediction.sigmoid()),-1))
    return Report(frozen.word(latent),prediction,policy,scores,latent,match)


def previous(frozen,state,queries):
    """Read the last row unconditionally, even if it belongs to another topic."""
    scores = state.new_full((len(state),queries.size(1),state.size(1)),-1.e4)
    scores[:,:,-1] = 0
    return consume(frozen,state,scores,None)
