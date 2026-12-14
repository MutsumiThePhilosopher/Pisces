"""One learned workspace for looking up an attachment and using its contents.

The resident owns observations. This module sees no day, source or person
IDs, search implementation, application object or observations from a
different branch. The same attention layers score a pre-question need for
evidence and later statements. The date heads are the existing, frozen
resident heads so the resulting state can also be passed to native READ.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import inquiry,texture
from .slate import Report


class Outlook(NamedTuple):
    workspace: torch.Tensor
    pointers: torch.Tensor
    value: torch.Tensor
    match: torch.Tensor


def percept(stream,text,*,question=False):
    """Reuse the resident's calibrated content; add generic surface overlap."""
    if not text or any(not isinstance(x,str) or not x or len(x)>256 for x in text):
        raise ValueError("bounded, nonempty text")
    x = stream.vector(text,question=question)
    return texture.decorate(x,text,stream.decoder.c,"surface")


def declare(semantic,state):
    logits = semantic.word(state)
    pages = semantic.predict(state)
    action = semantic.policy(torch.cat((state,pages.sigmoid()),-1))
    return logits,pages,action


def margin(z,action,fee):
    """Value of a read measured in expected correct later actions."""
    if (z.ndim!=1 or action.shape!=(len(z),2) or fee.shape!=z.shape
            or not torch.isfinite(action).all() or not torch.isfinite(z).all()
            or not ((fee>=0)&(fee<=1)).all()):
        raise ValueError("two possible ways to open the file and their price")
    advantages = z[:,None]*action-fee[:,None]
    return torch.cat((advantages,torch.zeros_like(fee[:,None])),1)


class Workspace(nn.Module):
    """Shared temporal attention to bounded H and I, yielding a 64-D W."""
    def __init__(self,c,tool_width=12):
        super().__init__()
        self.c = c
        d = c.hidden
        if d!=64 or c.slots!=8 or c.rank!=128 or c.row!=514:
            raise ValueError("incompatible resident geometry")
        self.width = tool_width
        def point(dim):
            return nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,d),nn.SiLU(),nn.LayerNorm(d))
        self.text = point(c.rank)
        self.shape = nn.Linear(c.row-2-c.rank,d)
        self.ask = point(c.rank)
        self.idle = nn.Parameter(torch.randn(1,1,d)*.25)
        self.internal = point(tool_width)
        self.cross = nn.Sequential(nn.Linear(4*d+len(c.channels)+3,d),nn.SiLU(),nn.LayerNorm(d))
        self.think = nn.ModuleList(nn.TransformerEncoderLayer(
            d,4,2*d,.08,activation="gelu",batch_first=True,norm_first=True) for _ in range(2))
        self.select = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        self.improve = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,32),nn.SiLU(),nn.Linear(32,1))
        self.map = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d))
        self.pulse = nn.Linear(d,d)
        nn.init.constant_(self.pulse.bias,-3.)

    def read(self,semantic,history,tool,query=None,*,time=True):
        b,t,r = history.shape
        if ((t,r)!=(self.c.slots,self.c.row) or tool.shape!=(b,7,self.width) or
                query is not None and (query.ndim!=3 or len(query)!=b or query.size(2)!=r-2)):
            raise ValueError("unexpected workspace inputs")
        n = 1 if query is None else query.size(1)
        seen = history[:,:,-1].bool()
        allowed = seen|~seen.any(-1,keepdim=True)
        position = torch.arange(t,device=history.device,dtype=history.dtype)[None].expand(b,t)/(t-1)
        age = torch.log1p(history[:,:,-2])/10.
        flags = torch.stack((position if time else position*0,age if time else age*0,seen.float()),-1)
        keys,meaning = semantic.unpack(history[:,:,:-2])
        v = self.text(meaning)+self.shape(keys.flatten(-2)*self.c.sketch**.5)
        if query is None:
            match = history.new_zeros(b,n,t,len(self.c.channels))
            question = self.idle.expand(b,n,-1)
        else:
            seek,request = semantic.unpack(query)
            match = torch.einsum("bshd,bkhd->bksh",keys,seek)*self.c.sketch**.5
            question = self.ask(request)
        previous = v[:,None].expand(-1,n,-1,-1)
        now = question[:,:,None].expand(-1,-1,t,-1)
        status = self.internal(tool).mean(1)[:,None,None].expand_as(now)
        joined = torch.cat((previous,now,previous*now,status,match,flags[:,None].expand(-1,n,-1,-1)),-1)
        thoughts = self.cross(joined).flatten(0,1)
        mask = (~allowed)[:,None].expand(-1,n,-1).flatten(0,1)
        for layer in self.think:
            thoughts = layer(thoughts,src_key_padding_mask=mask)
        weights = self.select(thoughts).reshape(b,n,t).masked_fill(~allowed[:,None],-1.e4)
        share = weights.softmax(-1)
        feature = (share[:,:,:,None]*thoughts.reshape(b,n,t,-1)).sum(2)
        context = share@(semantic.values(meaning)*seen[:,:,None])
        active = seen.any(-1)[:,None,None]
        workspace = (context+self.pulse(feature).sigmoid()*self.map(feature))*active
        value = self.improve(feature).squeeze(-1).sigmoid()*active.squeeze(-1)
        return Outlook(workspace,weights,value,match)

    def forward(self,semantic,history,tool,query,*,broadcast=True,time=True):
        if query is None:
            raise ValueError("only a real late query may elicit an answer")
        out = self.read(semantic,history,tool,query,time=time)
        z = out.workspace if broadcast else torch.zeros_like(out.workspace)
        return Report(*declare(semantic,z),out.pointers,z,out.match)

    def offers(self,semantic,observer,history,tool,ways,fee):
        if ways.shape!=(len(history),2,7):
            raise ValueError("two search expressions per waiting file")
        inquiry.check(ways)
        prior = self.read(semantic,history,tool)
        chance = torch.einsum("bka,ba->bk",ways,observer.mass(tool))
        return prior,chance,margin(prior.value[:,0],chance,fee)
