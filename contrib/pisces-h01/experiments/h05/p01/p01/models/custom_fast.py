"""Custom delta fast-weight candidate, NOT CMM or Plastic CTM.

Only data-bearing fast recurrent state P[V,K]. Actual synapse transformation
is (W_slow + P) @ k both during write prediction and query retrieval. All keys,
values, gates and head are trained. No explicit address table or rule solver.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from p01_schema import (
    EVENT_DIM,QUERY_DIM,NCLASS,ENTITY,RELATION,ACTION,QENTITY,QRELATION,QACTIONS
)

class FastWeightCore(nn.Module):
    def __init__(self,key_dim=32,value_dim=8,key_hidden=64,read_hidden=64):
        super().__init__()
        if not 4<=key_dim<=128 or not 4<=value_dim<=64:raise ValueError("capacity")
        self.key_dim=key_dim;self.value_dim=value_dim
        # Public schema cues; learned dense shared map, not one-hot addresses.
        # Query's first visible action slot; task uses one RULE action.
        shared_dim=16+3+4
        self.shared_key=nn.Sequential(nn.Linear(shared_dim,key_hidden),nn.Tanh(),nn.Linear(key_hidden,key_dim))
        self.event_residual=nn.Linear(EVENT_DIM,key_dim,bias=False)
        self.query_residual=nn.Linear(QUERY_DIM,key_dim,bias=False)
        self.value=nn.Sequential(nn.Linear(EVENT_DIM,read_hidden),nn.Tanh(),nn.Linear(read_hidden,value_dim),nn.Tanh())
        self.W=nn.Parameter(torch.empty(value_dim,key_dim))
        nn.init.normal_(self.W,std=.03)
        self.write=nn.Linear(EVENT_DIM+value_dim,1)
        self.forget=nn.Linear(EVENT_DIM+value_dim,1)
        nn.init.constant_(self.write.bias,1.5);nn.init.constant_(self.forget.bias,-4.0)
        self.head=nn.Sequential(nn.Linear(value_dim+QUERY_DIM,read_hidden),nn.Tanh(),nn.Linear(read_hidden,NCLASS))
        self.config={"key_dim":key_dim,"value_dim":value_dim,"key_hidden":key_hidden,"read_hidden":read_hidden}
    def initialize(self,model_version=None,scope=None,seed=0,batch=1):
        if not 1<=batch<=4096:raise ValueError("batch")
        return {"P":torch.zeros(batch,self.value_dim,self.key_dim,dtype=torch.float32)}
    @staticmethod
    def _check(x,dim):
        if x.ndim!=2 or x.shape[1]!=dim or x.device.type!="cpu":raise ValueError("CPU feature shape")
        if x.dtype!=torch.float32:raise ValueError("FP32")
        return x
    def _event_key(self,x):
        self._check(x,EVENT_DIM)
        shared=torch.cat([x[:,ENTITY],x[:,RELATION],x[:,ACTION]],dim=-1)
        return F.normalize(self.shared_key(shared)+.1*self.event_residual(x),dim=-1,eps=1e-6)
    def _query_key(self,q):
        self._check(q,QUERY_DIM)
        shared=torch.cat([q[:,QENTITY],q[:,QRELATION],q[:,QACTIONS.start:QACTIONS.start+4]],dim=-1)
        return F.normalize(self.shared_key(shared)+.1*self.query_residual(q),dim=-1,eps=1e-6)
    def _effective(self,state,k,disable_fast=False):
        # This exact transformation is the consumed fast-weight path.
        P=state["P"]
        if P.shape!=(k.shape[0],self.value_dim,self.key_dim):raise ValueError("state shape")
        W=self.W.unsqueeze(0).expand(k.shape[0],-1,-1)
        if not disable_fast: W=W+P
        return torch.bmm(W,k.unsqueeze(-1)).squeeze(-1)
    def observe(self,state,event,*,disable_write=False,disable_forget=False):
        x=self._check(event,EVENT_DIM)
        P=state["P"]
        if disable_write:
            # No other persistent state in this model, so freeze/no-write exact.
            return {"P":P.clone()}
        k=self._event_key(x)
        prior=self._effective(state,k)
        value=self.value(x)
        g=torch.sigmoid(self.write(torch.cat([x,prior],-1)))
        f=.1*torch.sigmoid(self.forget(torch.cat([x,prior],-1)))
        if disable_forget:f=torch.zeros_like(f)
        delta=torch.bmm((value-prior).unsqueeze(-1),k.unsqueeze(1))
        nextP=(P*(1-f.unsqueeze(-1))+g.unsqueeze(-1)*delta).clamp(-4.,4.)
        return {"P":nextP}
    def read_features(self,state,q,*,disable_fast=False):
        return self._effective(state,self._query_key(q),disable_fast)
    def begin_query(self,state,q,*,disable_fast=False):
        q=self._check(q,QUERY_DIM)
        return {"q":q,"r":self.read_features(state,q,disable_fast=disable_fast)}
    def think(self,query_state,tick_budget):
        if tick_budget!=0:raise ValueError("custom fast-weight P0.1 adaptation has no trained deliberation")
        return query_state
    def readout_tensor(self,query_state):
        return self.head(torch.cat([query_state["r"],query_state["q"]],-1))
    def feedback(self,state,verified_event):
        return self.observe(state,verified_event)
    def advance(self,state,elapsed_active_time,tick_budget):
        if tick_budget!=0:raise ValueError("no spontaneous computation claimed")
        return {"P":state["P"].clone()}
    def checkpoint(self,state):
        return {"P":state["P"].detach().cpu().numpy().astype(np.float32,copy=True)}
    def restore(self,snapshot):
        if set(snapshot)!={"P"}:raise ValueError("state keys")
        a=snapshot["P"]
        if a.dtype!=np.float32 or a.ndim!=3 or a.shape[1:]!=(self.value_dim,self.key_dim) or not np.isfinite(a).all():
            raise ValueError("state field mismatch")
        if not 1<=len(a)<=4096:raise ValueError("batch")
        return {"P":torch.from_numpy(a.copy())}
    def state_bytes(self,state):
        return state["P"].numel()*state["P"].element_size()
