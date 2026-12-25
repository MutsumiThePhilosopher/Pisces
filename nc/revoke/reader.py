import torch
from torch import nn
class Revoke(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(18,32,bias=False)
        self.k=nn.Linear(18,32,bias=False)
        self.pos=nn.Parameter(torch.zeros(3))
        self.local=nn.Sequential(nn.Linear(2,12),nn.Tanh(),nn.Linear(12,1))
        self.local.requires_grad_(False)
        self.support=nn.Sequential(nn.Linear(9,48),nn.Tanh(),nn.Linear(48,1))
    def forward(self,h,q):
        key,val,op=h.split((18,18,1),dim=-1)
        sim=self.q(2*q-1)@self.k(key).transpose(1,2)/32**.5
        weights=(sim+self.pos).softmax(-1)
        a,b=torch.broadcast_tensors(key[:,None],2*q[:,:,None]-1)
        match=self.local(torch.stack((a,b),-1)).squeeze(-1).sum(-1)
        signals=torch.stack([match/5,op.squeeze(-1)[:,None].expand_as(sim),sim/10],-1)
        return torch.cat([weights@val,self.support(signals.flatten(2))],-1)
