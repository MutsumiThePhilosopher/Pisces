import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
KINDS=('none','pool','gru','lstm','delta')
def mlp(d,h,o):
    return nn.Sequential(nn.Linear(d,h),nn.Tanh(),nn.Linear(h,o))
class Model(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.k=k
        if k=='delta':
            self.addr=mlp(8,64,16)
            self.value=mlp(13,32,8)
            self.rate=nn.Linear(13,1)
        elif k=='gru': self.cell=nn.GRU(13,128,batch_first=True)
        elif k=='lstm': self.cell=nn.LSTM(13,64,batch_first=True)
        elif k=='pool': self.emb=mlp(13,128,128)
        self.head=mlp(dict(delta=8,lstm=64,none=0).get(k,128)+8,128,5)
    def key(self,x):
        return F.normalize(self.addr(x[...,:8]),dim=-1)
    def encode(self,x,s=None,off=False):
        b=x.size(0)
        if s is None: s=x.new_zeros(b,0 if self.k=='none' else (self.addr[-1].out_features*self.value[-1].out_features if self.k=="delta" else 128))
        if off or self.k=='none': return s
        if self.k=='pool': return s+self.emb(x).sum(1)
        if self.k=='gru': return self.cell(x,s[None].contiguous())[1][0]
        if self.k=='lstm':
            initial=tuple(a[None].contiguous() for a in s.chunk(2,1))
            return torch.cat(self.cell(x,initial)[1],-1)[0]
        m=s.reshape(b,self.addr[-1].out_features,-1)
        for k,v,g in zip(self.key(x).unbind(1),self.value(x).tanh().unbind(1),self.rate(x).sigmoid().unbind(1)):
            err=v-(k[:,None]@m).squeeze(1)
            m=m+k[:,:,None]*(err*g)[:,None]
        return m.flatten(1)
    def answer(self,s,q):
        z=self.key(q)@s.reshape(s.size(0),self.addr[-1].out_features,-1) if self.k=='delta' else (
            s[:,:64] if self.k=='lstm' else s)[:,None].expand(-1,q.size(1),-1)
        return self.head(torch.cat([z,q[...,:8]],-1))
    def initialize(self,seed=0):
        return torch.zeros(1,0 if self.k=='none' else (self.addr[-1].out_features*self.value[-1].out_features if self.k=="delta" else 128))
    @torch.no_grad()
    def observe(self,s,x):
        return self.encode(torch.tensor(x)[None,None],s)
    feedback=observe
    def advance(self,s,elapsed,ticks):
        return s  # identity control only
    @torch.no_grad()
    def readout(self,s,q):
        return self.answer(s,torch.tensor(q)[None,None]).flatten().numpy()
    def checkpoint(self,s):
        return {'m':s.detach().numpy().copy()} if s.numel() else {'constant':np.zeros(1,np.float32)}
    def restore(self,a):
        expected=self.checkpoint(self.initialize())
        if a.keys()!=expected.keys(): raise ValueError("fields")
        k=next(iter(a))
        if a[k].dtype!=np.float32 or a[k].shape!=expected[k].shape or not np.isfinite(a[k]).all():
            raise ValueError("state")
        if k=='constant':
            if a[k].any(): raise ValueError("constant")
            return self.initialize()
        return torch.tensor(a[k])
def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        model=Model(KINDS[int(f['kind'].item())])
        model.load_state_dict({k:torch.tensor(f[k]) for k in f.files if k!='kind'})
    return model.eval().requires_grad_(False)
