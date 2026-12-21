"""Research-only learned state-conditioned delta-matrix value update.

No special transition arithmetic, decoded entity/role routing, or hidden rule
inputs. The candidate learns how to construct a write value from current event
and several dense learned reads of the same bounded persistent state. Matched
x-control uses identical parameters/ops but reads a constant identity operator
instead of memory in this additional residual path; old memory-dependent gates
remain exactly the same in both.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F
try:
    from models.core import Core,EVENT_DIM,_features
    from models.role_matrix import RoleMatrix
except ModuleNotFoundError as exc:
    if exc.name not in ("models","models.core","models.role_matrix"):raise
    from core import Core,EVENT_DIM,_features
    from role_matrix import RoleMatrix

class _ContextUpdate:
    def _setup_context(self,context_mode="state",context_heads=2,context_hidden=64):
        if context_mode not in ("state","x_control") or not 1<=context_heads<=4 or not 4<=context_hidden<=256:
            raise ValueError("context configuration")
        self.context_mode=context_mode
        self.context_heads=int(context_heads)
        self.context_hidden=int(context_hidden)
        self.context_queries=nn.ModuleList([nn.Linear(EVENT_DIM,self.key_dim)
                                            for _ in range(self.context_heads)])
        self.context_in=nn.Linear(EVENT_DIM+(1+self.context_heads)*self.value_dim,self.context_hidden)
        self.context_out=nn.Linear(self.context_hidden,self.value_dim)
        # Exact source function before contextual training, both comparisons.
        nn.init.zeros_(self.context_out.weight);nn.init.zeros_(self.context_out.bias)

    def _candidate_value(self,x,M,k,context_override=None):
        mode=self.context_mode if context_override is None else context_override
        if mode=="state":
            source=M
        elif mode=="x_control":
            # Constant rectangular identity, not history, indices or answer
            # lookup. Its only role is matching dense read shape/count while
            # keeping context input a learned function solely of visible x.
            source=torch.eye(self.value_dim,self.key_dim,dtype=M.dtype,device=M.device)
            source=source.unsqueeze(0).expand(M.shape[0],-1,-1)
        elif mode=="zero":
            source=torch.zeros_like(M)
        elif mode=="swap":
            if M.shape[0]<2:raise ValueError("context swap needs distinct donor")
            source=M.roll(1,0)
        else:raise ValueError("context control")
        keys=[k]+[F.normalize(head(x),p=2,dim=-1,eps=1e-6) for head in self.context_queries]
        views=[torch.bmm(source,key.unsqueeze(-1)).squeeze(-1) for key in keys]
        z=torch.tanh(self.context_in(torch.cat((x,*views),-1)))
        return torch.tanh(self.V(x)+self.context_out(z))

    def observe(self,state,x,*,disable_write=False,disable_forget=False,context_override=None):
        x=_features(x,EVENT_DIM)
        if disable_write:return state
        M=state["M"];k=self._key(x)
        # Original shared gate/read/write update unchanged.
        read=torch.bmm(M,k.unsqueeze(-1)).squeeze(-1)
        gate_input=torch.cat((x,read),-1)
        g=torch.sigmoid(self.write_gate(gate_input))
        f=torch.sigmoid(self.forget_gate(gate_input))*0.1
        if disable_forget:f=torch.zeros_like(f)
        v=self._candidate_value(x,M,k,context_override=context_override)
        delta=torch.bmm((v-read).unsqueeze(-1),k.unsqueeze(1))
        nextM=(M*(1-f.unsqueeze(-1))+g.unsqueeze(-1)*delta).clamp(-4.,4.)
        return {"M":nextM}

    def context_resources(self):
        linear=sum(p.in_features*p.out_features for p in self.context_queries)
        linear+=self.context_in.in_features*self.context_in.out_features
        linear+=self.context_out.in_features*self.context_out.out_features
        return {"extra_value_candidate_linear_macs":linear,
                "extra_dense_value_candidate_read_macs":(1+self.context_heads)*self.value_dim*self.key_dim,
                "context_parameters":sum(p.numel() for p in self.context_queries.parameters())+
                   sum(p.numel() for p in self.context_in.parameters())+sum(p.numel() for p in self.context_out.parameters()),
                "extra_persistent_bytes":0,"context_mode":self.context_mode}

class ContextWriteMatrix(_ContextUpdate,Core):
    def __init__(self,hidden=64,key_dim=16,value_dim=16,read_hidden=64,
                 context_mode="state",context_heads=2,context_hidden=64):
        Core.__init__(self,"matrix",hidden,key_dim,value_dim,read_hidden)
        self._setup_context(context_mode,context_heads,context_hidden)

class RoleContextWriteMatrix(_ContextUpdate,RoleMatrix):
    def __init__(self,hidden=64,key_dim=16,value_dim=16,read_hidden=64,
                 context_mode="state",context_heads=2,context_hidden=64):
        RoleMatrix.__init__(self,hidden,key_dim,value_dim,read_hidden)
        self._setup_context(context_mode,context_heads,context_hidden)

def from_base(base,*,mode="state",heads=2,context_hidden=64,address="original"):
    """Derivative from exact accepted source; candidate still needs own checks."""
    if base.kind!="matrix":raise ValueError("matrix base expected")
    if address=="role":
        src=base if getattr(base,"role_variant",False) else RoleMatrix.from_base(base)
        cls=RoleContextWriteMatrix
    elif address=="original" and not getattr(base,"role_variant",False):
        src=base;cls=ContextWriteMatrix
    else:raise ValueError("address mismatch")
    m=cls(src.hidden,src.key_dim,src.value_dim,src.read_hidden,
          context_mode=mode,context_heads=heads,context_hidden=context_hidden)
    missing,unexpected=m.load_state_dict(src.state_dict(),strict=False)
    if unexpected or not all(k.startswith("context_") for k in missing):
        raise ValueError("source weight mismatch")
    return m
