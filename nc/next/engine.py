import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
D=64
class Local(nn.Module):
    def __init__(self,kind,phase):
        super().__init__()
        self.kind=kind
        self.phase=phase
        self.key=nn.Linear(4,4,bias=False)
        self.val=nn.Linear(D,D,bias=False)
        self.gate=nn.Linear(D,1)
        if kind=='gru':self.gru=nn.GRU(D+4,4*D,batch_first=True)
        if kind=='pool':self.emb=nn.Sequential(nn.Linear(D+4,D*4),nn.Tanh())
        self.match=nn.Linear(D*3,D)
        self.score=nn.Linear(D,1)
        self.unknown=nn.Linear(D,1)
        self.layers=nn.ModuleList([nn.Linear(D,D) for _ in range(4 if kind=='ff' else 1)])
    def encode(self,x):
        n=len(x)
        slots=torch.eye(4).expand(n,4,4)
        u=torch.cat((slots,x),-1)
        if self.kind=='gru':return self.gru(u)[1].reshape(n,4,D)
        if self.kind=='pool':return self.emb(u).mean(1).view(n,4,D)
        m=x.new_zeros(n,4,D)
        if self.kind=='none':return m
        for k,v,g in zip(F.normalize(self.key(slots),dim=-1).unbind(1),self.val(x).unbind(1),self.gate(x).sigmoid().unbind(1)):
            err=v-(k[:,None]@m).squeeze(1)
            m=m+k[:,:,None]*(err*g)[:,None]
        return m
    def combine(self,m,q):
        a=m[:,None].expand(-1,q.size(1),4,D)
        b=q[:,:,None].expand_as(a)
        return self.match(torch.cat([a,b,a*b],-1)).tanh()
    def advance(self,h,k,elapsed,repeat=False):
        # No time/external channel; elapsed-only negative control
        original=h
        for i in range(k):
            f=self.layers[i if self.kind=='ff' else 0]
            h=h+0.15*f(h+(original if repeat else 0)).tanh()
        return h
    def read(self,h):
        return torch.cat([self.score(h).squeeze(-1),self.unknown(h.mean(-2))],-1)
    def forward(self,m,q,k):
        if self.phase=='idle':return self.read(self.combine(self.advance(m,k,k),q))
        return self.read(self.advance(self.combine(m,q),k,k))
