"""Fixed-shape CMM inference/training adapter. No data or evaluator imports."""
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F

FIELDS=('post','stm','ltm','alpha','beta','sync')
SHAPES=((236,),(236,10),(32,236),(236,),(236,),(236,))
def project(n,h,d):
    return nn.Sequential(nn.Linear(n,h),nn.Tanh(),nn.Linear(h,d))

class Frozen(nn.Module):
    def __init__(self,weights):
        super().__init__()
        self.w={k.removeprefix('rnn.recurrent_module.'):v.detach() for k,v in weights.items()}
        self.fade=(-15*self.w['synchronizer.parametrizations.r.original'].sigmoid()).exp()
        self.event=project(13,48,7)
        self.question=project(8,48,7)
        self.head=project(472,64,5)

    def init(self,n):
        z=torch.zeros(n,236)
        return (self.w['start_activated_state'].expand(n,-1),torch.zeros(n,236,10),
                self.w['start_ltm'].expand(n,-1,-1),z.clone(),z.clone(),z.clone())

    def linear(self,name,x):
        return F.linear(x,self.w[name+'.weight'],self.w.get(name+'.bias'))

    def norm(self,name,x):
        return F.layer_norm(x,(236,),self.w[name+'.weight'],self.w[name+'.bias'])

    def tick(self,s,x,lock=False):
        last,hist,bank,total,count,_=s
        n=len(x)
        item=self.linear('backbone.proj',x)
        a=self.linear('synapses.net.0',torch.cat([item,last],1)).tanh()
        raw=self.norm('synapses.net.3',self.linear('synapses.net.2',a))
        hist=torch.cat([hist[:,:,1:],raw.unsqueeze(-1)],2)
        mu='memory_updater.'
        block=mu+'blocks.0.'
        rows=torch.cat([self.w[mu+'sink'].expand(n,-1,-1),bank,hist.transpose(1,2)],1)
        values=self.norm(block+'attn_norm',rows)
        addresses=values+self.w[mu+'pos_emb']
        def heads(k,a):
            return self.linear(block+k+'_proj',a).view(n,43,4,59).transpose(1,2)
        v=heads('v',values).clone()
        v[:,:,0].zero_()
        mix=F.scaled_dot_product_attention(heads('q',addresses),heads('k',addresses),v)
        mixed=rows+self.linear(block+'out_proj',mix.transpose(1,2).reshape(n,43,236))
        new=mixed+self.linear(block+'ffn.2',F.silu(self.linear(block+'ffn.0',self.norm(block+'ffn_norm',mixed))))
        nextbank=bank if lock else self.norm(mu+'ltm_norm',new[:,1:33])
        a,b=torch.einsum('btd,tcd->bcd',new[:,33:],self.w['nlms.0.w1']).unbind(1)
        last=self.norm('nlms.3',a*b.sigmoid())
        left,right=[last.index_select(1,self.w['synchronizer.neuron_idxs_'+d]) for d in ['left','right']]
        total=total*self.fade+left*right
        count=count*self.fade+1
        read=F.rms_norm(total/count+1e-8,(236,),self.w['synchronizer.rmsn.weight'])
        return last,hist,nextbank,total,count,read

    def encode(self,x,s=None,lock=False):
        if s is None:s=self.init(len(x))
        for item in self.event(x).unbind(1):
            s=self.tick(s,item,lock)
        return s

    def answer(self,s,q,lock=False):
        b,n,_=q.shape
        st=tuple(t.repeat_interleave(n,0) for t in s)
        qx=self.question(q[:,:,:8]).reshape(b*n,7)
        st=self.tick(st,qx,lock)
        st=self.tick(st,torch.zeros_like(qx),lock)
        return self.head(torch.cat([st[0],st[-1]],1)).view(b,n,5)

    def initialize(self,seed=0):return self.init(1)
    def advance(self,s,elapsed,ticks):return s
    @torch.no_grad()
    def observe(self,s,x):return self.encode(torch.tensor(x)[None,None],s)
    feedback=observe
    @torch.no_grad()
    def readout(self,s,q):return self.answer(s,torch.tensor(q)[None,None]).flatten().numpy()
    def checkpoint(self,s):return {k:t.detach().numpy().copy() for k,t in zip(FIELDS,s,strict=True)}
    def restore(self,a):
        if set(a)!=set(FIELDS):raise ValueError('keys')
        for key,shape in zip(FIELDS,SHAPES):
            t=a[key]
            if t.dtype!=np.float32 or t.shape!=(1,*shape) or not np.isfinite(t).all():raise ValueError(key)
        if np.any(a['beta']<0):raise ValueError('negative beta')
        return tuple(torch.tensor(a[k]) for k in FIELDS)

def load_core(path):
    with np.load(path,allow_pickle=False) as f:
        m=Frozen({k[2:]:torch.tensor(f[k]) for k in f if k.startswith('w.')})
        m.load_state_dict({k[2:]:torch.tensor(f[k]) for k in f if k.startswith('a.')})
    return m.requires_grad_(False).eval()
