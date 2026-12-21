"""P0.1 research-only baseline neural cores, CPU and bounded numeric state.

No data generator, history store, I/O or solver imported. The only I/O below is fixed
slow-weight safe NPZ load/save. The shared entity feature is a public structured
projection, not a direct address: all learned keys are dense and trainable.
"""
from __future__ import annotations
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

EVENT_DIM=62
QUERY_DIM=44
NCLASS=9
E_ENTITY=slice(10,26)
Q_ENTITY=slice(4,20)
KINDS=("gru","lstm","static","stateless","matrix")

def _features(x,dim):
    t=torch.as_tensor(x,dtype=torch.float32,device="cpu")
    if t.ndim==1: t=t.unsqueeze(0)
    if t.ndim!=2 or t.shape[-1]!=dim: raise ValueError("feature shape")
    return t

def _zero(dtype,shape):
    return torch.zeros(shape,dtype=dtype,device="cpu")

class Core(nn.Module):
    def __init__(self,kind="gru",hidden=64,key_dim=16,value_dim=16,read_hidden=64):
        super().__init__()
        if kind not in KINDS: raise ValueError("kind")
        for n in (hidden,key_dim,value_dim,read_hidden):
            if not 4<=int(n)<=512: raise ValueError("dimension bound")
        self.kind=kind
        self.hidden=int(hidden); self.key_dim=int(key_dim); self.value_dim=int(value_dim); self.read_hidden=int(read_hidden)
        self.feature_dim=self.value_dim if kind=="matrix" else self.hidden
        if kind=="gru": self.cell=nn.GRUCell(EVENT_DIM+1,self.hidden)
        elif kind=="lstm": self.cell=nn.LSTMCell(EVENT_DIM+1,self.hidden)
        elif kind=="static": self.proj=nn.Linear(EVENT_DIM,self.hidden)
        elif kind=="matrix":
            # Dense learned base key sharing between write and query ensures the
            # same public entity feature CAN learn a common address; no fixed one-hot
            # memory address, per-entity index, or identity initialization.
            self.entity_key=nn.Linear(16,self.key_dim,bias=False)
            self.K=nn.Linear(EVENT_DIM,self.key_dim,bias=True)
            self.V=nn.Linear(EVENT_DIM,self.value_dim)
            self.Q=nn.Linear(QUERY_DIM,self.key_dim,bias=True)
            self.write_gate=nn.Linear(EVENT_DIM+self.value_dim,1)
            self.forget_gate=nn.Linear(EVENT_DIM+self.value_dim,1)
            nn.init.constant_(self.write_gate.bias,1.0)
            nn.init.constant_(self.forget_gate.bias,-4.0)
        self.head=nn.Sequential(nn.Linear(self.feature_dim+QUERY_DIM,self.read_hidden),
                                nn.Tanh(),nn.Linear(self.read_hidden,NCLASS))

    def initialize(self,model_version=None,scope=None,seed=0,batch=1):
        if not 1<=batch<=4096: raise ValueError("batch")
        if self.kind=="matrix": return {"M":torch.zeros(batch,self.value_dim,self.key_dim)}
        if self.kind=="stateless": return {}  # literally zero information/state bytes
        s={"h":torch.zeros(batch,self.hidden)}
        if self.kind=="lstm": s["c"]=torch.zeros(batch,self.hidden)
        if self.kind=="static": s["n"]=torch.zeros(batch,1)
        return s

    def _key(self,x):
        return F.normalize(self.entity_key(x[:,E_ENTITY])+0.1*self.K(x),p=2,dim=-1,eps=1e-6)

    def _query_key(self,q):
        return F.normalize(self.entity_key(q[:,Q_ENTITY])+0.1*self.Q(q),p=2,dim=-1,eps=1e-6)

    def _recurrent(self,state,x,elapsed_channel=0.0):
        # no event = zeros + elapsed channel; independent query not available.
        # advance() calls actual recurrent cell on no-input ticks, not replays.
        b=len(x)
        ext=torch.full((b,1),float(elapsed_channel),dtype=torch.float32,device=x.device)
        x=torch.cat((x,ext),-1)
        if self.kind=="gru": return {"h":self.cell(x,state["h"])}
        h,c=self.cell(x,(state["h"],state["c"])); return {"h":h,"c":c}

    def observe(self,state,x,*,disable_write=False,disable_forget=False):
        x=_features(x,EVENT_DIM)
        if self.kind=="stateless": return {}
        if disable_write: return state
        if self.kind in ("gru","lstm"): return self._recurrent(state,x)
        if self.kind=="static":
            return {"h":state["h"]+torch.tanh(self.proj(x)),"n":state["n"]+1}
        M=state["M"]
        k=self._key(x)
        read=torch.bmm(M,k.unsqueeze(-1)).squeeze(-1)
        gate_input=torch.cat((x,read),-1)
        g=torch.sigmoid(self.write_gate(gate_input))
        f=torch.sigmoid(self.forget_gate(gate_input))*0.1
        if disable_forget: f=torch.zeros_like(f)
        v=torch.tanh(self.V(x))
        delta=torch.bmm((v-read).unsqueeze(-1),k.unsqueeze(1))
        nextM=(M*(1-f.unsqueeze(-1))+g.unsqueeze(-1)*delta).clamp(-4.,4.)
        return {"M":nextM}

    def advance(self,state,elapsed_active_time,tick_budget):
        if not 0<=tick_budget<=16 or elapsed_active_time<0: raise ValueError("time/budget")
        if self.kind not in ("gru","lstm") or tick_budget==0: return state
        # Explicit normalized total elapsed channel supplied at every numerical tick:
        # external elapsed fixed while tick varies. Total time is not a per-tick
        # physical integration model. This is a separate time-conditioned baseline.
        elapsed=min(float(elapsed_active_time),100.)/100.
        x=torch.zeros(len(state["h"]),EVENT_DIM)
        for _ in range(tick_budget): state=self._recurrent(state,x,elapsed)
        return state

    def read_features(self,state,q,*,disable_read=False):
        q=_features(q,QUERY_DIM)
        if self.kind=="stateless" or disable_read: return torch.zeros(len(q),self.feature_dim)
        if self.kind=="static": return state["h"]/state["n"].clamp(min=1)
        if self.kind=="matrix":
            k=self._query_key(q)
            return torch.bmm(state["M"],k.unsqueeze(-1)).squeeze(-1)
        return state["h"]

    def begin_query(self,state,q,*,disable_read=False):
        q=_features(q,QUERY_DIM)
        # Query contains immutable refs to persistent state and actual direct read.
        # Neither begin_query nor readout writes the snapshot, labels or query answer.
        return {"persistent":state,"q":q,"r":self.read_features(state,q,disable_read=disable_read)}

    def think(self,query_state,tick_budget):
        if not 0<=tick_budget<=16: raise ValueError("tick")
        # B0/B3/B4/B5 shallow controls have no question-conditioned recurrence.
        # P0.1 deliberation adapters own that experimental computation separately.
        return query_state

    def readout_tensor(self,query_state,q=None):
        if q is not None: query_state=self.begin_query(query_state,q)
        return self.head(torch.cat((query_state["r"],query_state["q"]),-1))

    def readout(self,query_state,q=None):
        # Single-example bridge returns 1D logits, batch returns [B,9].
        with torch.no_grad(): y=self.readout_tensor(query_state,q).cpu().numpy()
        return y[0] if y.shape[0]==1 else y

    def feedback(self,state,x):
        # verified visible event only; no evaluator label or loss passed here.
        return self.observe(state,x)

    def checkpoint(self,state,watermark=None,model_version=None):
        return {k:v.detach().cpu().numpy().astype(np.float32,copy=True) for k,v in state.items()}

    def export_query_state(self,state):
        # Separately report total persistent snapshot bytes and query temporary bytes;
        # persistent is immutable shared ref, not additional live copied tensor.
        d={"p_"+k:v.detach().cpu().numpy().astype(np.float32,copy=True) for k,v in state["persistent"].items()}
        d.update({k:state[k].detach().cpu().numpy().astype(np.float32,copy=True) for k in ("q","r")})
        return d

    def restore(self,arrays):
        template=self.initialize()
        if set(arrays)!=set(template): raise ValueError("unexpected state keys")
        out={}
        for k,arr in arrays.items():
            if not isinstance(arr,np.ndarray) or arr.dtype!=np.float32 or tuple(arr.shape)!=tuple(template[k].shape) or not np.isfinite(arr).all():
                raise ValueError("state shape/dtype/finiteness")
            out[k]=torch.from_numpy(arr.copy())
        if self.kind=="matrix" and not (-4<=out["M"]).all() or self.kind=="matrix" and not (out["M"]<=4).all():
            raise ValueError("matrix bound")
        if self.kind=="static" and (out["n"]<0).any(): raise ValueError("counter")
        return out

    def save(self,path):
        info={"format":1,"kind":self.kind,"hidden":self.hidden,"key_dim":self.key_dim,
              "value_dim":self.value_dim,"read_hidden":self.read_hidden}
        obj={"__meta__":np.frombuffer(json.dumps(info,sort_keys=True).encode(),dtype=np.uint8)}
        obj.update({k:t.detach().cpu().numpy().astype(np.float32,copy=True) for k,t in self.state_dict().items()})
        np.savez(path,**obj)

def load_core(model_path):
    with np.load(model_path,allow_pickle=False) as z:
        if "__meta__" not in z.files or z["__meta__"].dtype!=np.uint8 or z["__meta__"].size>1024: raise ValueError("metadata")
        info=json.loads(z["__meta__"].tobytes())
        if set(info)!={"format","kind","hidden","key_dim","value_dim","read_hidden"} or info.pop("format")!=1: raise ValueError("format")
        core=Core(**info)
        expected=core.state_dict()
        if set(z.files)-{"__meta__"}!=set(expected): raise ValueError("weights keys")
        params={}
        for k,t in expected.items():
            arr=z[k]
            if arr.dtype!=np.float32 or tuple(arr.shape)!=tuple(t.shape) or not np.isfinite(arr).all(): raise ValueError("weights")
            params[k]=torch.from_numpy(arr.copy())
        core.load_state_dict(params,strict=True)
    return core.eval()

def encode_history(core,events):
    # Temporal sequence supplied from trusted model caller, [batch,event_time,62].
    if events.ndim!=3 or events.shape[2]!=EVENT_DIM: raise ValueError("event batch")
    s=core.initialize(batch=len(events))
    for i in range(events.shape[1]): s=core.observe(s,events[:,i])
    return s

def replicate_state(s,n):
    # Multi-query expanded tensor views indexed independently for each world.
    # The model never sees truth or query order before encoding.
    return {k:v.repeat_interleave(n,dim=0) for k,v in s.items()}

def state_resources(core):
    state=core.initialize()
    query=core.begin_query(state,torch.zeros(1,QUERY_DIM))
    checkpoint=core.checkpoint(state)
    return {"state_bytes":sum(v.nbytes for v in checkpoint.values()),
            "state_shapes":{k:list(v.shape) for k,v in checkpoint.items()},
            "query_scratch_bytes":sum(v.numel()*v.element_size() for k,v in query.items() if k in ("q","r")),
            "params":sum(x.numel() for x in core.parameters())}
