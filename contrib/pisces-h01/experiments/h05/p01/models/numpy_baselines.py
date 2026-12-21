"""CPU NumPy B0/B3/B4 fallback, fixed-capacity numeric state.
Independent from evaluator, no history or solver imports. Training gradients live in
train/numpy_foundation.py; this closed model has only inference/serialization methods.
"""
from __future__ import annotations
import json
import numpy as np

EVENT_DIM=62
QUERY_DIM=44
NCLASS=9

def sigmoid(x): return 1/(1+np.exp(-np.clip(x,-30,30)))

def feats(x,d):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim==1:x=x[None,:]
    if x.ndim!=2 or x.shape[1]!=d: raise ValueError("shape")
    return x

class Core:
    def __init__(self,kind="gru",hidden=64,read_hidden=64,seed=11):
        if kind not in ("gru","lstm","static","stateless") or not 4<=hidden<=512 or not 4<=read_hidden<=512:raise ValueError("kind/dim")
        self.kind=kind;self.hidden=hidden;self.read_hidden=read_hidden;self.feature_dim=hidden
        rng=np.random.default_rng(seed);self.params={}
        def weight(name,n,m):
            self.params[name]=rng.uniform(-np.sqrt(6/(n+m)),np.sqrt(6/(n+m)),size=(n,m)).astype(np.float32)
        def bias(name,n):self.params[name]=np.zeros(n,np.float32)
        if kind=="gru":
            for g in "zrn":
                weight("W"+g,EVENT_DIM+1,hidden);weight("U"+g,hidden,hidden);bias("b"+g,hidden)
        elif kind=="lstm":
            weight("W",EVENT_DIM+1,4*hidden);weight("U",hidden,4*hidden);bias("b",4*hidden)
            self.params["b"][hidden:2*hidden]=1
        elif kind=="static":
            weight("W",EVENT_DIM,hidden);bias("b",hidden)
        weight("W1",hidden+QUERY_DIM,read_hidden);bias("b1",read_hidden)
        weight("W2",read_hidden,NCLASS);bias("b2",NCLASS)

    def initialize(self,model_version=None,scope=None,seed=0,batch=1):
        if not 1<=batch<=4096:raise ValueError("batch")
        if self.kind=="stateless":return {}
        s={"h":np.zeros((batch,self.hidden),np.float32)}
        if self.kind=="lstm":s["c"]=np.zeros_like(s["h"])
        if self.kind=="static":s["n"]=np.zeros((batch,1),np.float32)
        return s

    def _cell(self,s,x,elapsed=0.0):
        p=self.params;h=s["h"]
        x=np.concatenate((x,np.full((len(x),1),elapsed,np.float32)),axis=1)
        if self.kind=="gru":
            z=sigmoid(x@p["Wz"]+h@p["Uz"]+p["bz"])
            r=sigmoid(x@p["Wr"]+h@p["Ur"]+p["br"])
            n=np.tanh(x@p["Wn"]+(r*h)@p["Un"]+p["bn"])
            return {"h":(1-z)*h+z*n}
        g=x@p["W"]+h@p["U"]+p["b"]
        i,f,o=[sigmoid(a) for a in np.split(g[:,:3*self.hidden],3,axis=1)]
        n=np.tanh(g[:,3*self.hidden:])
        c=f*s["c"]+i*n
        return {"h":o*np.tanh(c),"c":c}

    def observe(self,s,x,*,disable_write=False):
        x=feats(x,EVENT_DIM)
        if disable_write:return s
        if self.kind=="stateless":return {}
        if self.kind=="static":return {"h":s["h"]+np.tanh(x@self.params["W"]+self.params["b"]),"n":s["n"]+1}
        return self._cell(s,x)

    def advance(self,s,elapsed_active_time,tick_budget):
        if not 0<=tick_budget<=16 or elapsed_active_time<0:raise ValueError("elapsed/ticks")
        if self.kind not in ("gru","lstm"):return s
        for _ in range(tick_budget):
            s=self._cell(s,np.zeros((len(s["h"]),EVENT_DIM),np.float32),min(100.,elapsed_active_time)/100.)
        return s

    def read_features(self,s,q,*,disable_read=False):
        q=feats(q,QUERY_DIM)
        if self.kind=="stateless" or disable_read:return np.zeros((len(q),self.hidden),np.float32)
        if self.kind=="static":return s["h"]/np.maximum(s["n"],1)
        return s["h"]

    def begin_query(self,s,q,*,disable_read=False):
        q=feats(q,QUERY_DIM)
        return {"persistent":s,"q":q,"r":self.read_features(s,q,disable_read=disable_read)}

    def think(self,qs,tick_budget):
        if not 0<=tick_budget<=16:raise ValueError("tick")
        return qs

    def readout(self,qs,q=None):
        if q is not None:qs=self.begin_query(qs,q)
        p=self.params
        l=np.tanh(np.concatenate((qs["r"],qs["q"]),axis=1)@p["W1"]+p["b1"])@p["W2"]+p["b2"]
        return l[0] if len(l)==1 else l

    def feedback(self,s,x):return self.observe(s,x)

    def checkpoint(self,s,watermark=None,model_version=None):return {k:v.copy() for k,v in s.items()}

    def restore(self,a):
        t=self.initialize()
        if set(t)!=set(a):raise ValueError("state keys")
        for k,x in a.items():
            if not isinstance(x,np.ndarray) or x.dtype!=np.float32 or x.shape!=t[k].shape or not np.isfinite(x).all():raise ValueError("state")
        if self.kind=="static" and (a["n"]<0).any():raise ValueError("counter")
        return self.checkpoint(a)

    def export_query_state(self,qs):return {**{"p_"+k:v.copy() for k,v in qs["persistent"].items()},"q":qs["q"].copy(),"r":qs["r"].copy()}

    def save(self,path):
        meta=json.dumps({"version":1,"kind":self.kind,"hidden":self.hidden,"read_hidden":self.read_hidden},sort_keys=True).encode()
        np.savez(path,__meta__=np.frombuffer(meta,dtype=np.uint8),**self.params)

def load_core(path):
    with np.load(path,allow_pickle=False) as z:
        if "__meta__" not in z.files or z["__meta__"].dtype!=np.uint8 or z["__meta__"].size>1024:raise ValueError("meta")
        meta=json.loads(z["__meta__"].tobytes())
        if set(meta)!={"version","kind","hidden","read_hidden"} or meta.pop("version")!=1:raise ValueError("version")
        m=Core(**meta)
        if set(z.files)-{"__meta__"}!=set(m.params):raise ValueError("param names")
        for k,a in m.params.items():
            q=z[k]
            if q.dtype!=a.dtype or q.shape!=a.shape or not np.isfinite(q).all():raise ValueError("param")
            m.params[k]=q.copy()
    return m

def state_resources(core):
    s=core.initialize()
    q=core.begin_query(s,np.zeros((1,QUERY_DIM),np.float32))
    return {"state_bytes":sum(x.nbytes for x in s.values()),"state_shapes":{k:list(v.shape) for k,v in s.items()},
            "query_scratch_bytes":sum(q[k].nbytes for k in ("q","r")),
            "params":sum(x.size for x in core.params.values())}
