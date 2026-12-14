"""A small alternative to absolute-position attention over episodes.

A question learns content relevance without time, then a soft temporal
rank of each candidate within the attended mass. The signs of the
preferences, and whether time should matter at all, are learned. No
assumption about a particular number of relevant notices, a query role
or the order in which independent tasks appear is supplied.
"""
import torch
from torch import nn

from .slate import Report,Resolver


def relative_signals(weights,ages,*,use_order=True,use_gaps=True):
    # weights [B,Q,H,S], ages [B,S]. A larger row index indicates a later
    # arrival, while a larger age indicates an earlier one.
    if (weights.ndim!=4 or ages.ndim!=2 or len(weights)!=len(ages)
            or weights.size(3)!=ages.size(1)):
        raise ValueError("bad attention geometry")
    s = weights.size(-1)
    ordinal = torch.arange(s,device=weights.device)
    relation = (ordinal[:,None]-ordinal[None,:]).to(weights.dtype).sign()
    t = ages[:,None,:]-ages[:,:,None]
    duration = (t.sign()*t.abs().log1p()/10.).clamp(-2.,2.)
    zero = torch.zeros_like(weights)
    rank = weights@relation.T if use_order else zero
    gap = torch.einsum("bqhi,bji->bqhj",weights,duration) if use_gaps else zero
    return torch.cat([rank,gap],2).transpose(-2,-1)


class Relative(Resolver):
    """Relative coordinates condition the same prediction and action heads."""
    def __init__(self,c,heads=4):
        super().__init__(c)
        h = c.hidden
        self.heads = heads
        self.link = nn.Sequential(nn.Linear(3*h+len(c.channels),h),nn.SiLU(),nn.LayerNorm(h))
        self.affinity = nn.Linear(h,heads)
        self.relation = nn.Linear(h+2*heads,h)
        # Modulate relative time features by an independent question signal.
        self.order = nn.Linear(h,2*heads)

    def forward(self,state,queries,*,time=True,similarity=True,order=True,gaps=True):
        b,s,r = state.shape
        if (s!=self.c.slots or r!=self.c.row or queries.ndim!=3 or len(queries)!=b or
                queries.size(2)!=r-2):
            raise ValueError("invalid basis or batch shape")
        k = queries.size(1)
        present = state[:,:,-1].bool()
        allowed = present|(~present.any(1,keepdim=True))
        keys,content = self.unpack(state[:,:,:-2])
        seek,q = self.unpack(queries)
        match = torch.einsum("bshd,bkhd->bksh",keys,seek)*self.c.sketch**.5
        if not similarity:
            match = torch.zeros_like(match)
        x = self.events(content)[:,None].expand(-1,k,-1,-1)
        question = self.questions(q)
        y = question[:,:,None].expand_as(x)
        joint = self.link(torch.cat((x,y,x*y,match),-1))
        affinities = self.affinity(joint).transpose(2,3).masked_fill(~allowed[:,None,None],-1.e4)
        time_features = relative_signals(affinities.softmax(-1),state[:,:,-2],
                                         use_order=time and order,use_gaps=time and gaps)
        relation = time_features*self.order(question)[:,:,None]
        a = self.relation(torch.cat((joint,relation),-1)).reshape(b*k,s,-1)
        mask = (~allowed)[:,None].expand(-1,k,-1).reshape(b*k,s)
        for layer in self.mixer:
            a = layer(a,src_key_padding_mask=mask)
        scores = self.pointer(a).reshape(b,k,s).masked_fill(~allowed[:,None],-1.e4)
        values = self.values(content)*present[:,:,None]
        latent = scores.softmax(-1)@values
        forecast = self.predict(latent)
        policy = self.policy(torch.cat([latent,forecast.sigmoid()],-1))
        return Report(self.word(latent),forecast,policy,scores,latent,match)
