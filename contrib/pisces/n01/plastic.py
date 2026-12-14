"""A bounded, gated delta memory for numeric prediction errors.

This acts on observed feedback only. It has no knowledge of events, tools,
names, permissions or language. No instance persists across experimental runs.
"""
import math
import numpy as np


class Matrix:
    def __init__(self,heads,key_dim,value_dim):
        if min(heads,key_dim,value_dim)<1:
            raise ValueError("empty head")
        self.f = np.zeros((heads,value_dim,key_dim),dtype=np.float32)

    def advance(self,seconds,half_life):
        if not math.isfinite(seconds) or seconds<0 or half_life<=0 or not math.isfinite(half_life):
            raise ValueError("invalid time")
        self.f *= 2.**(-seconds/half_life)

    def _key(self,k):
        x = np.asarray(k,dtype=self.f.dtype)
        if x.shape!=(len(self.f),self.f.shape[-1]) or not np.isfinite(x).all():
            raise ValueError("invalid key")
        norm = np.linalg.norm(x,axis=1,keepdims=True)
        if not np.all(np.isfinite(norm)&(norm>0)):
            raise ValueError("missing direction")
        return x/norm

    def read(self,q):
        return np.einsum("hvk,hk->hv",self.f,self._key(q))

    def feedback(self,k,v,gate):
        if not math.isfinite(gate) or not 0<=gate<=1:
            raise ValueError("invalid update strength")
        if gate==0:
            return
        key = self._key(k)
        target = np.asarray(v,dtype=self.f.dtype)
        if target.shape!=self.f.shape[:2] or not np.isfinite(target).all():
            raise ValueError("invalid value")
        error = target-np.einsum("hvk,hk->hv",self.f,key)
        self.f += gate*error[:,:,None]*key[:,None,:]
