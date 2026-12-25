import numpy as np,torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.version.cuda is None
class Predict(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.enc=nn.Linear(64,64)
        if kind=='gru':self.gru=nn.GRU(66,128,batch_first=True)
        self.inp=nn.Linear(322,128)
        self.fuse=nn.Linear(256,128)
        self.layers=nn.ModuleList([nn.Linear(128,128) for i in range(4 if kind.startswith('ff') else 1)])
        self.read=nn.Linear(128,32)
    def observe(self,m,x):
        v=self.enc(x[:,:64]).tanh()
        if self.kind=='none':return m
        if self.kind=='gru':return self.gru(torch.cat([v,x[:,64:]],1)[:,None],m[None])[1][0]
        return m+(x[:,64:,None]*v[:,None,:]).flatten(1)
    def encode(self,x):
        m=x.new_zeros(len(x),128)
        for u in x.unbind(1):m=self.observe(m,u)
        return m
    def combine(self,m,q):
        r=self.inp(q).tanh()
        return self.fuse(torch.cat([m[:,None].expand_as(r),r],-1)).tanh()
    def advance(self,h,t,repeat=False):
        initial=h
        for i in range(t):
            layer=self.layers[i if self.kind.startswith('ff') else 0]
            h=h+.15*layer(h+(initial if repeat else 0)).tanh()
        return h
    def forward(self,x,q,t):
        m=self.encode(x)
        if self.kind.endswith('idle'):return self.read(self.combine(self.advance(m,t),q))
        return self.read(self.advance(self.combine(m,q),t))
def loss(z,y):
    return sum(F.cross_entropy(s.flatten(0,1),u.flatten()) for s,u in zip(z.split([2,10,10,10],-1),y.unbind(-1)))
