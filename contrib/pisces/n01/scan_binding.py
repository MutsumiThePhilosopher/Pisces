"""Directional gated retrieval from the fixed resident memory.

A single scan mechanism handles all observations. Which evidence to keep
and how strongly to prefer a direction are learned from experience. No
slot labels, names, task types or publication flags enter the computation.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .rivals import consume


def survival(logits,present,*,ordered=True):
    """Log masses of two normalized scans. Missing rows have no retention effect."""
    if logits.ndim!=3 or present.shape!=(len(logits),logits.size(2)) or present.dtype!=torch.bool:
        raise ValueError("invalid temporal mask")
    use = present[:,None]
    write = F.logsigmoid(logits)
    leave = F.logsigmoid(-logits)*use
    older = leave.cumsum(-1)-leave
    later = leave.flip(-1).cumsum(-1).flip(-1)-leave
    if not ordered:
        older = later = 0.
    log_mass = torch.stack((write+older,write+later),-2)
    valid = use | ~use.any(-1,keepdim=True)
    return F.log_softmax(log_mass.masked_fill(~valid[:,:,None],-1.e4),-1)


class ReadAlong(nn.Module):
    def __init__(self,c,width=48):
        super().__init__()
        self.c = c
        def project():
            return nn.Sequential(nn.LayerNorm(c.rank),nn.Linear(c.rank,width),nn.SiLU(),nn.Dropout(.1))
        self.notice = project()
        self.intent = project()
        self.link = nn.Sequential(nn.Linear(width*3+len(c.channels),width),nn.SiLU(),nn.Linear(width,1))
        self.route = nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2))

    def forward(self,frozen,state,queries,*,temporal=True,similarity=True,history=True):
        c = self.c
        if state.ndim!=3 or tuple(state.shape[1:])!=(c.slots,c.row) or queries.ndim!=3 or (
                queries.size(0)!=len(state) or queries.size(2)!=c.row-2 or not queries.size(1)):
            raise ValueError("invalid impressions")
        if not history:
            state = torch.zeros_like(state)
        keys,events = frozen.unpack(state[:,:,:-2])
        patterns,questions = frozen.unpack(queries)
        match = torch.einsum("bshd,bkhd->bksh",keys,patterns)*c.sketch**.5
        if not similarity:
            match = torch.zeros_like(match)
        x = self.notice(events)[:,None].expand(-1,queries.size(1),-1,-1)
        q = self.intent(questions)
        y = q[:,:,None].expand_as(x)
        weights = self.link(torch.cat((x,y,x*y,match),-1)).squeeze(-1)
        masses = survival(weights,state[:,:,-1].bool(),ordered=temporal)
        route = self.route(q).log_softmax(-1)
        scores = torch.logsumexp(masses+route[:,:,:,None],-2)
        return consume(frozen,state,scores,match)
