"""Causal, bounded memory for independent notices, later queries and offline actions."""
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Spec:
    width: int
    channels: tuple = (0,1,2,3)
    slots: int = 8
    rank: int = 128
    sketch: int = 96
    hidden: int = 64
    answers: int = 8
    depth: int = 2
    dropout: float = .10
    basis_seed: int = 93713

    @property
    def row(self):
        # lexical/context keys, projected content, elapsed time, validity
        return len(self.channels)*self.sketch+self.rank+2

    @property
    def bytes(self):
        return self.slots*self.row*4


class Compressed(nn.Module):
    """Fit unsupervised directions once from training sentences. No runtime lookup."""
    def __init__(self,spec):
        super().__init__()
        self.c = c = spec
        n = len(c.channels)
        self.register_buffer("center",torch.zeros(2,n,c.width))
        self.register_buffer("basis",torch.zeros(n*c.width,c.rank))
        rng = torch.Generator().manual_seed(c.basis_seed)
        self.register_buffer("sketch",torch.randn(c.width,c.sketch,generator=rng))

    def normalized(self,vectors,is_question):
        rows = vectors[...,self.c.channels,:]
        return F.normalize(rows-self.center[int(is_question)],dim=-1)

    @torch.no_grad()
    def calibrate(self,notices,questions):
        if min(len(notices),len(questions))<2 or len(notices)+len(questions)<self.c.rank+2:
            raise ValueError("insufficient independent texts for basis")
        for q,data in enumerate((notices,questions)):
            self.center[q].copy_(data[:,self.c.channels].mean(0))
        x = torch.cat((self.normalized(notices,False),self.normalized(questions,True))).flatten(1)
        u,v = torch.linalg.eigh((x@x.T).double())
        if not u[-self.c.rank]>1.e-6:
            raise ValueError("rank deficient observations")
        self.basis.copy_(x.T@(v[:,-self.c.rank:]/u[-self.c.rank:].sqrt()).float())

    def forward(self,vectors,is_question=False):
        signals = self.normalized(vectors,is_question)
        keys = F.normalize(signals@self.sketch,dim=-1)
        content = signals.flatten(-2)@self.basis
        return torch.cat((keys.flatten(-2),content),-1)


class Memory(nn.Module):
    """Each arrival consumes one FIFO slot. Internal reads never mutate the state."""
    def __init__(self,spec):
        super().__init__()
        self.c = spec
        self.project = Compressed(spec)

    def empty(self,batch):
        return self.project.basis.new_zeros(batch,self.c.slots,self.c.row)

    def observe(self,old,vectors,seconds):
        if (old.shape[1:]!=(self.c.slots,self.c.row) or len(old)!=len(vectors) or
                seconds.shape!=(len(old),) or not torch.isfinite(seconds).all() or (seconds<0).any()):
            raise ValueError("invalid state or elapsed time")
        row = self.project(vectors)
        tail = self.age(old,seconds)[:,1:]
        appended = torch.cat([row,torch.zeros_like(row[:,:1]),torch.ones_like(row[:,:1])],1)
        return torch.cat([tail,appended[:,None]],1)

    def age(self,old,seconds):
        if (not torch.isfinite(seconds).all() or (seconds<0).any() or seconds.shape!=(len(old),)):
            raise ValueError("invalid interval")
        elapsed = old[:,:,-2]+seconds[:,None]*old[:,:,-1]
        return torch.cat([old[:,:,:-2],elapsed[:,:,None],old[:,:,-1:]],2)

    def packed(self,rows,dt,valid):
        """Fast replay of projected training messages. Missing rows are left padding."""
        if (rows.size(1)!=self.c.slots or rows.size(2)!=self.c.row-2 or
                rows.shape[:2]!=dt.shape or dt.shape!=valid.shape or valid.dtype!=torch.bool or
                (valid[:,:-1]&~valid[:,1:]).any() or (dt<0).any() or not torch.isfinite(dt).all()):
            raise ValueError("bad temporal layout")
        times = (dt.float()*valid).cumsum(1)
        age = times[:,-1:]-times
        return torch.cat((rows*valid[:,:,None],(age*valid)[:,:,None],valid.float()[:,:,None]),2)


class Report(NamedTuple):
    word: torch.Tensor
    forecast: torch.Tensor
    policy: torch.Tensor
    scores: torch.Tensor
    context: torch.Tensor
    similarities: torch.Tensor


class Resolver(nn.Module):
    """Select a source with learned temporal attention, then use a common latent.

    The language scores here use a small eight-class head, not a generative LM.
    The forecast concerns actual rows on seven pages. Deferring is an eighth
    policy option; no oracle signal from a deferral is treated as an observation.
    """
    def __init__(self,c):
        super().__init__()
        self.c = c
        self.memory = Memory(c)
        h = c.hidden
        def block():
            return nn.Sequential(nn.LayerNorm(c.rank),nn.Dropout(c.dropout),nn.Linear(c.rank,h),
                                 nn.SiLU(),nn.LayerNorm(h))
        self.events = block()
        self.questions = block()
        self.values = block()
        self.link = nn.Linear(3*h+len(c.channels)+2,h)
        self.mixer = nn.ModuleList(nn.TransformerEncoderLayer(
            h,4,h*2,c.dropout,activation="gelu",batch_first=True,norm_first=True) for _ in range(c.depth))
        self.pointer = nn.Sequential(nn.LayerNorm(h),nn.Linear(h,1))
        self.word = nn.Linear(h,c.answers)
        self.predict = nn.Sequential(nn.Linear(h,h),nn.SiLU(),nn.Linear(h,c.answers-1))
        self.policy = nn.Sequential(nn.Linear(h+c.answers-1,h),nn.SiLU(),nn.Linear(h,c.answers))

    def unpack(self,x):
        return x[...,:-self.c.rank].unflatten(-1,(len(self.c.channels),self.c.sketch)),x[...,-self.c.rank:]

    def forward(self,state,queries,*,time=True,similarity=True):
        # Queries are encoded independently. No mixing between question rows.
        b,s,r = state.shape
        if (s!=self.c.slots or r!=self.c.row or queries.ndim!=3 or len(queries)!=b or
                queries.size(2)!=r-2):
            raise ValueError("invalid basis or batch shape")
        k = queries.size(1)
        present = state[:,:,-1].bool()
        allowed = present|(~present.any(1,keepdim=True))
        keys,content = self.unpack(state[:,:,:-2])
        seek,q = self.unpack(queries)
        similarities = torch.einsum("bshd,bkhd->bksh",keys,seek)*self.c.sketch**.5
        if not similarity:
            similarities = torch.zeros_like(similarities)
        pos = torch.arange(s,device=state.device,dtype=state.dtype).expand(b,-1)/(s-1)
        age = torch.log1p(state[:,:,-2])/10.
        clocks = torch.stack((pos,age),-1) if time else state.new_zeros((b,s,2))
        x = self.events(content)[:,None].expand(-1,k,-1,-1)
        y = self.questions(q)[:,:,None].expand_as(x)
        pairs = torch.cat((x,y,x*y,similarities,clocks[:,None].expand(-1,k,-1,-1)),3)
        a = self.link(pairs).reshape(b*k,s,-1)
        mask = (~allowed)[:,None].expand(-1,k,-1).reshape(b*k,s)
        for layer in self.mixer:
            a = layer(a,src_key_padding_mask=mask)
        scores = self.pointer(a).reshape(b,k,s).masked_fill(~allowed[:,None],-1.e4)
        values = self.values(content)*present[:,:,None]
        latent = scores.softmax(-1)@values
        forecast = self.predict(latent)
        policy = self.policy(torch.cat([latent,forecast.sigmoid()],-1))
        return Report(self.word(latent),forecast,policy,scores,latent,similarities)
