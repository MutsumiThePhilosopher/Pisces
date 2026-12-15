"""A learned sampling profile for action-centred observations.

Learn where consequential details tend to be, using only the predictive
value of historical contacts. The profile starts flat. A 48-number address
can retain the most informative locations after dense training. This changes
how the same action memory is keyed, not its contents or the evidence API.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import recall,relation


@dataclass(frozen=True)
class Spec:
    pixels: int = 48
    joint: bool = True

    def __post_init__(self):
        if not 8<=self.pixels<=288:
            raise ValueError("invalid aperture")


class Aperture(nn.Module):
    def __init__(self,count):
        super().__init__()
        self.count = count
        self.profile = nn.Parameter(torch.zeros(1,1,6,12))

    def coefficients(self):
        weights = F.interpolate(self.profile,(12,24),mode="bilinear",align_corners=False).flatten()
        return weights.clamp(-6,6).exp()

    def forward(self,patches):
        scale = self.coefficients()
        pixels = patches.flatten(1)
        if self.count<scale.numel():
            order = scale.detach().argsort(stable=True,descending=True)[:self.count]
            pixels = pixels.index_select(1,order)
            scale = scale[order]
        return pixels*scale


class Index(recall.Index):
    def __init__(self,c,spec):
        super().__init__(c)
        self.look = Aperture(spec.pixels)
        self.rank = nn.Sequential(nn.Linear(15,32),nn.SiLU(),nn.Linear(32,1))

    def weights(self,query,action,keys,commands):
        # Spatial position is used to *look*, not as evidence for identity.
        active = action[:,None,2:].expand(-1,keys.size(1),-1)
        older = commands[:,:,2:]
        motion = torch.cat([active,older,(active-older).abs()],-1)
        common = self.rank(motion).squeeze(-1)
        sim = (query[:,None]*keys).sum(-1)
        logits = common+sim*self.temperature.clamp(-4,4).exp()+self.offset
        return torch.cat([logits.new_zeros(len(logits),1),logits],1).log_softmax(1)


class World(recall.World):
    def __init__(self,base,settings=recall.Spec(),spec=Spec()):
        nn.Module.__init__(self)
        self.base = base
        self.c = base.c
        self.spec = spec
        self.index = Index(settings,spec)
        self.limit = settings.size

    def merge(self,base,mass,state):
        old = recall.compress(state.field,self.index.c.side)
        combined = self.index.alternatives(base,mass,old,state.effects)
        return relation.factor_motion(base,combined,mass) if self.spec.joint else combined

    def forecast(self,state,motor,horizon):
        base = self.base.forecast(self.sensory(state),motor,horizon)
        if state.keys is None:
            return base
        query = self.index.encode(recall.keyhole(state.field,motor))
        mass = self.index.weights(query,motor,state.keys,state.commands)
        return self.merge(base,mass,state)
