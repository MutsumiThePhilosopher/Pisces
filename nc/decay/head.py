import torch
from torch import nn
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(18,32,bias=False)
        self.k=nn.Linear(18,32,bias=False)
    def forward(self,f,q,center,proj):
        x=((f-center)@proj).view(len(f),3,36)
        key,val=x.split(18,dim=-1)
        a=self.q(2*q-1)@self.k(key).transpose(1,2)/32**.5
        return a.softmax(-1)@val
def fast(s):
    return torch.cat((s[0],s[1].flatten(1)),1)
