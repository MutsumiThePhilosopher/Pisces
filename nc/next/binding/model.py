import torch
from torch import nn
import torch.nn.functional as F
def map_input(size):
    return nn.Sequential(nn.Linear(41,48),nn.Tanh(),nn.Linear(48,size))
class Step(nn.Module):
    def __init__(self):
        super().__init__()
        self.address=nn.Linear(48,16)
        self.fuse=nn.Linear(64,48)
    def forward(self,m,h):
        k=F.normalize(self.address(h),dim=-1)
        return h+self.fuse(torch.cat([h,k@m],-1)).tanh()
class Bind(nn.Module):
    def __init__(self,kind,read):
        super().__init__()
        self.kind=kind
        self.read=read
        if kind=='delta':self.writer=map_input(33)
        elif kind=='gru':self.gru=nn.GRU(41,256,batch_first=True)
        else:self.pool=map_input(256)
        self.start=map_input(48)
        self.first=Step()
        self.nexts=nn.ModuleList([Step() for _ in range(4 if read=='ff' else 1)])
        self.head=nn.Linear(48,4)
        if read=="direct":self.direct=nn.Sequential(nn.Linear(297,64),nn.Tanh(),nn.Linear(64,4))
    def encode(self,x):
        if self.kind=='gru':return self.gru(x)[1][0].reshape(-1,16,16)
        if self.kind=='pool':return self.pool(x).sum(1).reshape(-1,16,16)
        m=x.new_zeros(len(x),16,16)
        for item in self.writer(x).unbind(1):
            k,v,g=item.split((16,16,1),-1)
            k=F.normalize(k)
            m=m+k.unsqueeze(-1)*((v.tanh()-(k[:,None]@m).squeeze(1))*g.sigmoid()).unsqueeze(1)
        return m
    def advance(self,m,h,n,off=0):
        for step in range(n):h=self.nexts[off+step if self.read=='ff' else 0](m,h)
        return h
    def forward(self,m,q,n):
        if self.read=="direct":return self.direct(torch.cat([m.flatten(1)[:,None].expand(-1,q.shape[1],-1),q],-1))
        h=self.first(m,self.start(q))
        return self.head(self.advance(m,h,n))
