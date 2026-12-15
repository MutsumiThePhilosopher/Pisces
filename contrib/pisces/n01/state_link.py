"""Differentiable N01 state augmentation and a conditional Qwen adapter.

Each row belongs to one actual source in chronological order. A proposal
cannot replace its sensory basis. Keep the physical state intact, learn a
recurrent extension of it and make the extension readable inside the frozen
decoder. The tensors have no persistent meaning apart from their references
and the versioned interface that produced them.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Layout:
    hidden: int
    field: int
    slot: int
    belief: int
    width: int = 48
    rank: int = 16
    experts: int = 3
    heads: int = 3
    recent: int = 4
    outputs: int = 3

    def __post_init__(self):
        if min(vars(self).values())<1 or self.width%self.heads:
            raise ValueError("invalid interface dimensions")


class Context(NamedTuple):
    """Numeric blocks. A row tag is a stable receipt reference outside autograd."""
    sensory: torch.Tensor
    memory: torch.Tensor
    recurrent: torch.Tensor
    forecast: torch.Tensor

    def bank(self,rows,recent=4):
        # Negative positions are masked. Do not wrap to the end of a sequence.
        previous = rows[:,None]-torch.arange(recent,device=rows.device)
        history = self.memory[previous.clamp_min(0)]
        history = history.masked_fill(previous[:,:,None,None]<0,0)
        return torch.cat((self.sensory[rows],self.recurrent[rows,None],history.flatten(1,2)),1)


def cross(q,k,v,heads):
    b,n,d = q.shape
    def split(x):
        return x.reshape(b,-1,heads,d//heads).transpose(1,2)
    weights = (split(q)@split(k).transpose(-1,-2)/math.sqrt(d//heads)).softmax(-1)
    return (weights@split(v)).transpose(1,2).reshape(b,n,d)


def normalize(x):
    return F.layer_norm(x.float(),(x.shape[-1],))


class Link(nn.Module):
    """The same blocks for actions, inner speech, observations and theory.

    Input axes are time, slots and feature dimension. There is no table of
    concepts, applications, actors or actions. Experts are softly allocated
    per token, with no assignments imposed by the caller.
    """
    def __init__(self,c):
        super().__init__()
        self.c = c
        d,h,r = c.width,c.hidden,c.rank
        self.field = nn.Sequential(nn.Linear(c.field,d),nn.SiLU(),nn.Linear(d,d))
        self.slot = nn.Linear(c.slot,d)
        self.belief = nn.Linear(c.belief,d)
        self.write = nn.Linear(h,d,bias=False)
        self.bind = nn.Linear(d,2*d,bias=False)
        self.stamp = nn.Sequential(nn.Linear(3*d,d),nn.SiLU(),nn.Linear(d,d))
        self.update = nn.GRU(d,d,batch_first=True)
        self.effects = nn.Sequential(nn.Linear(2*d,d),nn.SiLU(),nn.Linear(d,c.outputs))
        self.query = nn.Linear(h,d,bias=False)
        self.keys = nn.Linear(d,d,bias=False)
        self.values = nn.Linear(d,d,bias=False)
        self.route = nn.Linear(3*d,c.experts)
        self.reduce = nn.Linear(3*d,r*c.experts,bias=False)
        self.adapt = nn.Parameter(torch.empty(c.experts,r,h))
        nn.init.normal_(self.adapt,std=.004)

    def observe(self,field,slots,belief):
        # Preserve spatial and object tokens, no semantic segmentation or names.
        return torch.cat((self.slot(slots),self.belief(belief.softmax(-1))[:,None],
                          self.field(field)),1)

    def propose(self,sensory,content):
        shown = self.write(normalize(content))
        key,value = self.bind(normalize(sensory)).chunk(2,-1)
        recalled = cross(shown,key,value,self.c.heads)
        delta = self.stamp(torch.cat((shown,recalled,shown*recalled),-1))
        return shown+delta

    def integrate(self,sensory,content,initial=None,*,keep=None):
        """Return a *derived* replayable state. Never mutate the physical state.

        keep=False skips a semantic write, including the recurrent update.
        The associated physical slots are still available to the reader.
        """
        if len(sensory)!=len(content) or not len(content):
            raise ValueError("one contextual state per accepted write")
        proposal = self.propose(sensory,content)
        if initial is None:
            initial = proposal.new_zeros(1,1,self.c.width)
        summaries = proposal.mean(1)
        if keep is None:
            recurrent = self.update(summaries[None],initial)[0][0]
        else:
            if keep.shape!=(len(content),) or keep.dtype!=torch.bool:
                raise ValueError("one admission bit per write")
            proposal = proposal.masked_fill(~keep[:,None,None],0)
            prior = initial[0]
            if bool(keep.any()):
                changed = self.update(summaries[keep][None],initial)[0][0]
                prior = torch.cat((prior,changed),0)
            recurrent = prior[keep.long().cumsum(0)]
        workspace = torch.cat((recurrent,sensory.mean(1)),-1)
        return Context(sensory,proposal,recurrent,self.effects(workspace))

    def project(self,field,slots,belief,content,**kwargs):
        return self.integrate(self.observe(field,slots,belief),content,**kwargs)

    def read(self,hidden,bank):
        """A low-rank change *before* the frozen last feed-forward block."""
        if hidden.ndim!=3 or bank.ndim!=3 or bank.shape[0]!=hidden.shape[0]:
            raise ValueError("one causally prior state per sequence")
        query = self.query(normalize(hidden))
        context = normalize(bank)
        recalled = cross(query,self.keys(context),self.values(context),self.c.heads)
        u = torch.cat((query,recalled,query*recalled),-1)
        mixture = self.route(u).softmax(-1)
        code = self.reduce(u).unflatten(-1,(self.c.experts,self.c.rank))
        z = (F.silu(code)*mixture.unsqueeze(-1)).flatten(-2)
        change = z@self.adapt.flatten(0,1)
        scale = hidden.float().square().mean(-1,keepdim=True).sqrt().detach()
        return (hidden.float()+change*scale).to(hidden.dtype)

    def theory(self,context,row,semantics):
        """Bind a currently applicable, provenance-checked theory working set.

        This is a temporary read. Recompute after a cut; never turn a hypothesis
        into an independent sensory transition in the recurrent trace.
        """
        original = context.bank(row,self.c.recent)
        if semantics is None or not len(semantics):
            return original
        if len(row)!=1:
            raise ValueError("one theory working set at a time")
        physical = context.sensory[row].expand(len(semantics),-1,-1)
        return torch.cat((original,self.propose(physical,semantics).flatten(0,1)[None]),1)


@contextmanager
def coupled(language,link,bank):
    """One scoped hook for prefill and every decoded token, including cached KV.

    Qwen's residual bypass is unchanged. The adapted activation is consumed
    by its own layer norm, gate, up/down projections, final norm and LM head.
    """
    if any(p.requires_grad for p in language.parameters()):
        raise ValueError("a frozen backbone is required")
    target = language.layers[-1].post_attention_layernorm
    def adapt(_,inputs):
        return (link.read(inputs[0],bank),)
    handle = target.register_forward_pre_hook(adapt)
    try:
        yield
    finally:
        handle.remove()
