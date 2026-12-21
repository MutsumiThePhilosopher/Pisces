"""Fully trainable bounded delta-rule associative memory, NumPy reference.
All projections are learned, no decoded entity, op, future question or solver.
One matrix per history. BPTT analytically differentiates every event update.
"""
from __future__ import annotations
import numpy as np
from p01_schema import EVENT_DIM as E,QUERY_DIM as Q,NCLASS as C

def norm(x): 
    d=np.sqrt(np.maximum(np.sum(x*x,axis=-1,keepdims=True),1e-8)); return x/d,d
def norm_grad(k,d,g):return (g-k*np.sum(k*g,axis=-1,keepdims=True))/d
class Matrix:
    def __init__(self,seed=11,K=16,V=16):
        self.K,self.V=K,V
        rng=np.random.default_rng(seed)
        def rand(a,b):return rng.normal(0,1/np.sqrt(a),(a,b)).astype(np.float32)
        self.p={'ke':rand(E,K),'qe':rand(Q,K),'ve':rand(E,V),'ge':rand(E,1),'gb':np.zeros(1,np.float32),'head':rand(V,C),'bias':np.zeros(C,np.float32)}
        self.m={k:np.zeros_like(v) for k,v in self.p.items()};self.v={k:np.zeros_like(v) for k,v in self.p.items()};self.step=0
    def initial(self,B):return np.zeros((B,self.K,self.V),np.float32)
    def encode(self,x,trace=False,initial=None):
        # x [batch,events,E]; all-zero event used for batch-only padding. 
        W=self.p;M=self.initial(len(x)) if initial is None else initial.copy();cache=[]
        for a in x.transpose(1,0,2):
            active=(np.abs(a).sum(-1,keepdims=True)>0).astype(np.float32)
            k,d=norm(a@W['ke']);v=np.tanh(a@W['ve']);g=1/(1+np.exp(-(a@W['ge']+W['gb'])));g*=active
            err=v-np.einsum('bkv,bk->bv',M,k)
            if trace:cache.append((a,M,k,d,v,g,err,active))
            M=M+np.einsum('bk,bv->bkv',g*k,err)
        return M,cache
    def read(self,M,q,trace=False):
        k,d=norm(q@self.p['qe']);r=np.einsum('bqk,bkv->bqv',k,M)
        logits=r@self.p['head']+self.p['bias']
        return (logits,(k,d,r)) if trace else logits
    def loss_grad(self,x,M,cache,q,y):
        W=self.p; logits,(k,d,r)=self.read(M,q,True);z=logits-logits.max(-1,keepdims=True);probs=np.exp(z);probs/=probs.sum(-1,keepdims=True)
        b,t=np.indices(y.shape);loss=-np.log(np.maximum(probs[b,t,y],1e-30)).mean()
        G=probs.copy();G[b,t,y]-=1;G/=y.size
        grads={name:np.zeros_like(v) for name,v in W.items()}
        grads['head']=r.reshape(-1,self.V).T@G.reshape(-1,C);grads['bias']=G.sum((0,1))
        dr=G@W['head'].T;dk=np.einsum('bqv,bkv->bqk',dr,M)
        grads['qe']=q.reshape(-1,Q).T@norm_grad(k,d,dk).reshape(-1,self.K)
        dm=np.einsum('bqk,bqv->bkv',k,dr)
        for a,old,k,d,v,g,err,active in reversed(cache):
            u=np.einsum('bkv,bk->bv',dm,k)
            dg=np.sum(u*err,axis=-1,keepdims=True)*g*(1-g)*active
            dv=g*u*(1-v*v)
            dk=g*(np.einsum('bkv,bv->bk',dm,err)-np.einsum('bkv,bv->bk',old,u))
            dk=norm_grad(k,d,dk)
            grads['ge']+=a.T@dg;grads['gb']+=dg.sum(0);grads['ve']+=a.T@dv;grads['ke']+=a.T@dk
            dm=dm-np.einsum('bk,bv->bkv',g*k,u)
        return float(loss),grads,float((logits.argmax(-1)==y).mean())
    def update(self,grads,lr=.003):
        self.step+=1;t=self.step; sz=np.sqrt(sum(float((v*v).sum()) for v in grads.values()));scale=min(1,5/(sz+1e-8))
        for k,g in grads.items():
            g=g*scale;self.m[k]=.9*self.m[k]+.1*g;self.v[k]=.999*self.v[k]+.001*g*g
            self.p[k]-=lr*(self.m[k]/(1-.9**t))/(np.sqrt(self.v[k]/(1-.999**t))+1e-8)
    def save(self,path):
        np.savez(path,**self.p)
