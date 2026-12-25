"""Small CPU PyTorch baseline core. No history stores, network, solver or action API."""
from __future__ import annotations
import json
import numpy as np
import torch
from torch import nn
from schema import D, NCLASS, OPS, tick_features

class NeuralCore(nn.Module):
    def __init__(self, kind="gru", hidden=64, read_hidden=64):
        super().__init__()
        if kind not in ("gru","lstm","static","stateless","gru_ff4"): raise ValueError("model kind")
        if hidden < 8 or hidden > 256 or read_hidden > 2048 or read_hidden < 8: raise ValueError("size bounds")
        self.kind=kind; self.hidden=hidden; self.read_hidden=read_hidden
        if kind in ("gru","gru_ff4"): self.cell=nn.GRUCell(D,hidden)
        elif kind=="lstm": self.cell=nn.LSTMCell(D,hidden)
        elif kind=="static": self.proj=nn.Linear(D,hidden)
        self.head=nn.Sequential(nn.Linear(hidden+D,read_hidden),nn.Tanh(),nn.Linear(read_hidden,NCLASS))

    def initialize(self,model_version=None,scope=None,seed=0,batch=1):
        # No randomness from history; scope metadata stays outside numerical model.
        s={"h":torch.zeros(batch,self.hidden)}
        if self.kind=="lstm": s["c"]=torch.zeros(batch,self.hidden)
        if self.kind=="static": s["n"]=torch.zeros(batch,1)
        return s

    @staticmethod
    def _x(x):
        t=torch.as_tensor(x,dtype=torch.float32,device="cpu")
        if t.ndim==1: t=t.unsqueeze(0)
        if t.ndim!=2 or t.shape[1]!=D: raise ValueError("feature shape")
        return t

    def observe(self,state,x):
        x=self._x(x)
        if self.kind in ("gru","gru_ff4"): return {"h":self.cell(x,state["h"])}
        if self.kind=="lstm":
            h,c=self.cell(x,(state["h"],state["c"])); return {"h":h,"c":c}
        if self.kind=="static": return {"h":state["h"]+torch.tanh(self.proj(x)),"n":state["n"]+1}
        return state

    def advance(self,state,elapsed_active_time,tick_budget):
        if not 0<=tick_budget<=16: raise ValueError("bounded tick budget")
        if elapsed_active_time<0: raise ValueError("time")
        if self.kind in ("static","stateless","gru_ff4"): return state
        # No old input re-observation. Time bucket is visible elapsed, not hidden answer.
        dt=max(1,min(5,int(round(elapsed_active_time/max(1,tick_budget)))))
        x=torch.as_tensor(tick_features(dt)).expand(state["h"].shape[0],-1)
        for _ in range(tick_budget): state=self.observe(state,x)
        return state

    def readout_tensor(self,state,q):
        h=state["h"]
        if self.kind=="static": h=h/state["n"].clamp(min=1)
        return self.head(torch.cat((h,self._x(q)),dim=1))

    def readout(self,state,q):
        q1=np.ndim(q)==1
        with torch.no_grad(): x=self.readout_tensor(state,q).cpu().numpy()
        return x[0] if q1 else x

    def feedback(self,state,x):
        # Feedback feature must originate from verified visible event. No evaluator label path.
        return self.observe(state,x)

    def checkpoint(self,state,watermark=None,model_version=None):
        return {k:v.detach().cpu().numpy().astype(np.float32,copy=True) for k,v in state.items()}

    def restore(self,arrays):
        template=self.initialize()
        if set(arrays)!=set(template): raise ValueError("unexpected state keys")
        out={}
        for k,a in arrays.items():
            if not isinstance(a,np.ndarray) or a.dtype!=np.float32 or a.shape!=tuple(template[k].shape) or not np.isfinite(a).all():
                raise ValueError("bad state shape/dtype/finiteness")
            out[k]=torch.from_numpy(a.copy())
        return out

    def save(self,path):
        meta=json.dumps({"format":1,"kind":self.kind,"hidden":self.hidden,"read_hidden":self.read_hidden},
                        sort_keys=True).encode()
        obj={"__meta__":np.frombuffer(meta,dtype=np.uint8)}
        obj.update({k:t.detach().cpu().numpy() for k,t in self.state_dict().items()})
        np.savez(path,**obj)

def load_core(model_path):
    with np.load(model_path,allow_pickle=False) as z:
        meta=json.loads(z["__meta__"].tobytes())
        if set(meta)!={"format","kind","hidden","read_hidden"} or meta["format"]!=1: raise ValueError("format")
        core=NeuralCore(meta["kind"],int(meta["hidden"]),int(meta["read_hidden"]))
        expected=core.state_dict()
        if set(z.files)-{"__meta__"}!=set(expected): raise ValueError("model keys")
        params={}
        for k,t in expected.items():
            a=z[k]
            if a.dtype!=np.float32 or tuple(a.shape)!=tuple(t.shape) or not np.isfinite(a).all(): raise ValueError("weights")
            params[k]=torch.from_numpy(a.copy())
        core.load_state_dict(params,strict=True)
    return core.eval()

def encode_history(core,x):
    s=core.initialize(batch=x.shape[0])
    for k in range(x.shape[1]): s=core.observe(s,x[:,k])
    return s

def analytical_macs(core,events,ticks):
    h=core.hidden; r=core.read_hidden
    c=3*h*(h+D) if core.kind in ("gru","gru_ff4") else 4*h*(h+D) if core.kind=="lstm" else h*D if core.kind=="static" else 0
    steps=events+ticks if core.kind in ("gru","lstm") else events
    return int(steps*c+(h+D)*r+r*NCLASS)
