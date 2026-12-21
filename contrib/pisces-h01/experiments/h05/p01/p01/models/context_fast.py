"""Custom factorized dense key correction, not official CMM/Plastic CTM."""
import torch
from torch import nn
from torch.nn import functional as F
from p01_schema import EVENT_DIM,QUERY_DIM,ENTITY,RELATION,ACTION,QENTITY,QRELATION,QACTIONS
from p01.models.custom_fast import FastWeightCore

class ContextFastCore(FastWeightCore):
    """Replace only learned shared-key geometry; keep 1KiB P and delta rule.
    
    Every address remains a dense function of public cues. Context and role
    projections interact multiplicatively; no context-specific memory banks,
    indexing, hardcoded identity map, or future-question information.
    """
    def __init__(self):
        super().__init__(key_dim=32,value_dim=8,key_hidden=64,read_hidden=64)
        # Exactly 3616 parameters, matching original 23->64->32 block.
        self.shared_key = nn.ModuleDict({
            "context":nn.Sequential(nn.Linear(16,48),nn.Tanh(),nn.Linear(48,32)),
            "role":nn.Sequential(nn.Linear(7,30),nn.Tanh(),nn.Linear(30,32)),
        })
        self.config.update(shared_key="factorized_dense_product",context_hidden=48,role_hidden=30)
    def _shared(self, context, role):
        c=torch.tanh(self.shared_key["context"](context))
        r=torch.tanh(self.shared_key["role"](role))
        # Normalize before the unchanged learned residual path; no slot index.
        return F.normalize(c*r,dim=-1,eps=1e-6)
    def _event_key(self,x):
        self._check(x,EVENT_DIM)
        role=torch.cat([x[:,RELATION],x[:,ACTION]],dim=-1)
        return F.normalize(self._shared(x[:,ENTITY],role)+.1*self.event_residual(x),dim=-1,eps=1e-6)
    def _query_key(self,q):
        self._check(q,QUERY_DIM)
        role=torch.cat([q[:,QRELATION],q[:,QACTIONS.start:QACTIONS.start+4]],dim=-1)
        return F.normalize(self._shared(q[:,QENTITY],role)+.1*self.query_residual(q),dim=-1,eps=1e-6)
