"""Stable research model loader for optional dense role projection variant.

Training-only edge auxiliary weights are deliberately absent here.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
try:
    from models.deliberation import DeliberationModel
    from models.role_matrix import RoleMatrix
except ModuleNotFoundError as exc:
    if exc.name not in ("models","models.deliberation","models.role_matrix"):raise
    from deliberation import DeliberationModel
    from role_matrix import RoleMatrix

class RoleDeliberation(DeliberationModel):
    def __init__(self,foundation,*args,**kwargs):
        if not getattr(foundation,"role_variant",False):
            raise ValueError("role foundation required")
        super().__init__(foundation,*args,**kwargs)
    def save(self,path):
        f={k:getattr(self.foundation,k) for k in ("hidden","key_dim","value_dim","read_hidden")}
        m={"format":1,"foundation_type":"role_matrix","foundation":f,"kind":self.kind,
           "hidden":self.hidden,"max_ticks":self.max_ticks,"idle_hidden":self.idle_hidden,
           "freeze_foundation":self.freeze_foundation}
        arrays={k:p.detach().cpu().numpy().copy() for k,p in self.state_dict().items()}
        if any(a.dtype!=np.float32 or not np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("nonfinite or invalid tensor")
        arrays["__meta__"]=np.frombuffer(json.dumps(m,sort_keys=True).encode(),dtype=np.uint8)
        p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
        np.savez(p,**arrays)

def load_core(path):
    with np.load(path,allow_pickle=False) as z:
        raw=z["__meta__"]
        if raw.dtype!=np.uint8 or raw.size>2048:raise ValueError("metadata")
        meta=json.loads(raw.tobytes())
        keys={"format","foundation_type","foundation","kind","hidden","max_ticks","idle_hidden","freeze_foundation"}
        if set(meta)!=keys or meta.pop("format")!=1 or meta.pop("foundation_type")!="role_matrix":
            raise ValueError("role checkpoint")
        f=meta.pop("foundation")
        if set(f)!={"hidden","key_dim","value_dim","read_hidden"}:raise ValueError("foundation spec")
        model=RoleDeliberation(RoleMatrix(**f),**meta)
        tmpl=model.state_dict()
        if set(z.files)-{"__meta__"}!=set(tmpl):raise ValueError("checkpoint keys")
        st={}
        for k,t in tmpl.items():
            x=z[k]
            if x.dtype!=np.float32 or x.shape!=tuple(t.shape) or not np.isfinite(x).all():
                raise ValueError(k)
            st[k]=torch.from_numpy(x.copy())
        model.load_state_dict(st,strict=True);return model.eval()
