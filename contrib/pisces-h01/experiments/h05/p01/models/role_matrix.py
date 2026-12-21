"""Research variant: learn dense conjunctive role/key projections.

Public slot fields are encoded by learned linear maps, not fixed addresses.
Existing validated matrix topology retained; new role parameters zero-init, so
initial function exactly preserves earlier base behavior at same state budget.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

try:
    from models.core import Core,E_ENTITY,Q_ENTITY
except ModuleNotFoundError as exc:
    if exc.name not in ("models","models.core"): raise
    from core import Core,E_ENTITY,Q_ENTITY
from p01_schema import OP,RELATION,ACTION,QOP,QRELATION,QACTIONS,QNACTIONS,QHOPS

class RoleMatrix(Core):
    def __init__(self,hidden=64,key_dim=16,value_dim=16,read_hidden=64):
        super().__init__("matrix",hidden,key_dim,value_dim,read_hidden)
        self.role_variant=True
        # Roles use publicly observed op/relation/action features. Projection
        # weights are fully learned; no manual mapping from role to a slot.
        self.role_event_gate=nn.Linear(10+3+4,self.key_dim,bias=True)
        self.role_event_add=nn.Linear(10+3+4,self.key_dim,bias=True)
        self.role_query_gate=nn.Linear(4+3+6+12+3,self.key_dim,bias=True)
        self.role_query_add=nn.Linear(4+3+6+12+3,self.key_dim,bias=True)
        for p in (self.role_event_gate,self.role_event_add,self.role_query_gate,self.role_query_add):
            nn.init.zeros_(p.weight);nn.init.zeros_(p.bias)

    @classmethod
    def from_base(cls,old):
        if old.kind!="matrix" or getattr(old,"role_variant",False):
            raise ValueError("matrix source expected")
        m=cls(old.hidden,old.key_dim,old.value_dim,old.read_hidden)
        missed,unexpected=m.load_state_dict(old.state_dict(),strict=False)
        wanted={f"role_{side}_{mode}.{p}" for side in ("event","query") for mode in ("gate","add") for p in ("weight","bias")}
        if set(missed)!=wanted or unexpected: raise ValueError("role initialization key mismatch")
        return m

    def _key(self,x):
        fields=torch.cat((x[:,OP],x[:,RELATION],x[:,ACTION]),-1)
        entity=self.entity_key(x[:,E_ENTITY])
        role_gate=torch.tanh(self.role_event_gate(fields))
        role_add=self.role_event_add(fields)
        return F.normalize(entity*(1+role_gate)+0.1*self.K(x)+role_add,p=2,dim=-1,eps=1e-6)

    def _query_key(self,q):
        fields=torch.cat((q[:,QOP],q[:,QRELATION],q[:,QHOPS],q[:,QACTIONS],q[:,QNACTIONS]),-1)
        entity=self.entity_key(q[:,Q_ENTITY])
        role_gate=torch.tanh(self.role_query_gate(fields))
        role_add=self.role_query_add(fields)
        return F.normalize(entity*(1+role_gate)+0.1*self.Q(q)+role_add,p=2,dim=-1,eps=1e-6)
