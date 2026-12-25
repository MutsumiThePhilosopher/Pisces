from torch import nn
import torch
import torch.nn.functional as F
class Think(nn.Module):
    def __init__(self,phase,kind):
        super().__init__()
        self.phase=phase
        self.kind=kind
        self.input=nn.Linear(64+41,64)
        self.head=nn.Linear(64,4)
        self.blocks=nn.ModuleList([nn.Linear(128,64) for _ in range(4 if kind=='ff' else 1)])
    def fuse(self,m,q):
        return self.input(torch.cat((m[:,None].expand(-1,q.shape[1],-1),q),-1)).tanh()
    def evolve(self,m,h,n,off=0,repeat=None,elapsed=4):
        if h.ndim==3:m=m[:,None].expand_as(h)
        for j in range(n):
            layer=self.blocks[off+j if self.kind=='ff' else 0]
            h=h+0.15*layer(torch.cat([h if repeat is None else h+repeat,m],-1)).tanh()
        return h
    def forward(self,m,q,n):
        if self.phase=='idle':h=self.fuse(self.evolve(m,m,n),q)
        else:h=self.evolve(m,self.fuse(m,q),n)
        return self.head(h)
