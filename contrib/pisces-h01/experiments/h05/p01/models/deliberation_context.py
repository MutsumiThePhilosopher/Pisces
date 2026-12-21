"""Safe context-write research checkpoint loading; no evaluator or aux labels."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
try:
    from models.deliberation import DeliberationModel
    from models.context_write_matrix import ContextWriteMatrix,RoleContextWriteMatrix
except ModuleNotFoundError as exc:
    if exc.name not in ("models","models.deliberation","models.context_write_matrix"):raise
    from deliberation import DeliberationModel
    from context_write_matrix import ContextWriteMatrix,RoleContextWriteMatrix

class ContextDeliberation(DeliberationModel):
    def __init__(self,foundation,*args,**kwargs):
        if not getattr(foundation,"context_mode",None):
            raise ValueError("context foundation")
        super().__init__(foundation,*args,**kwargs)
    def save(self,path):
        f={k:getattr(self.foundation,k) for k in ("hidden","key_dim","value_dim","read_hidden","context_mode","context_heads","context_hidden")}
        m={"format":1,"foundation_type":"role_context" if getattr(self.foundation,"role_variant",False) else "context",
            "foundation":f,"kind":self.kind,"hidden":self.hidden,"max_ticks":self.max_ticks,
            "idle_hidden":self.idle_hidden,"freeze_foundation":self.freeze_foundation}
        arrays={n:v.detach().cpu().numpy().copy() for n,v in self.state_dict().items()}
        if any(a.dtype!=np.float32 or not np.isfinite(a).all() for a in arrays.values()):raise ValueError("weights")
        arrays["__meta__"]=np.frombuffer(json.dumps(m,sort_keys=True).encode(),dtype=np.uint8)
        p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);np.savez(p,**arrays)

def load_core(path):
    with np.load(path,allow_pickle=False) as z:
        raw=z["__meta__"]
        if raw.dtype!=np.uint8 or raw.size>2048:raise ValueError("metadata")
        m=json.loads(raw.tobytes())
        ex={"format","foundation_type","foundation","kind","hidden","max_ticks","idle_hidden","freeze_foundation"}
        if set(m)!=ex or m.pop("format")!=1:raise ValueError("format")
        ftype=m.pop("foundation_type")
        if ftype not in ("context","role_context"):raise ValueError("foundation type")
        f=m.pop("foundation")
        if set(f)!={"hidden","key_dim","value_dim","read_hidden","context_mode","context_heads","context_hidden"}:
            raise ValueError("foundation spec")
        ft=RoleContextWriteMatrix if ftype=="role_context" else ContextWriteMatrix
        model=ContextDeliberation(ft(**f),**m);tmpl=model.state_dict()
        if set(z.files)-{"__meta__"}!=set(tmpl):raise ValueError("checkpoint keys")
        st={}
        for k,v in tmpl.items():
            a=z[k]
            if a.dtype!=np.float32 or a.shape!=tuple(v.shape) or not np.isfinite(a).all():raise ValueError(k)
            st[k]=torch.from_numpy(a.copy())
        model.load_state_dict(st,strict=True);return model.eval()
