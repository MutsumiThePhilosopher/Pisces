"""A shared, conditional low-rank adapter for sensory and semantic memory.

In the first fitted link 168 spatial and object tokens could dominate
twenty language cells. More importantly an unconditional query-to-output
path could learn the format alone. Separate the two attention distributions,
let sensed state modulate the language lookup, and factor every update by
the retrieved value. All object and field weights are learned.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn

from .episode_pairs import TrainingView
from .state_link import Layout,Link,cross,normalize


def innovations(trace,bindings):
    """Changes knowable *at read time*, including periods without coverage."""
    field = trace.tensors["field"]
    rows = []
    for b in bindings:
        i = trace.loc[b.scene]
        scene = trace.scenes[i]
        observed = (i>0 and not scene["gap"] and scene["elapsed"] is not None)
        # Lag of a completed write is known at commit, not at decision start.
        # Only expose prior intervals to all consumers.
        delta = (field[i]-field[i-1]).abs() if observed else torch.zeros_like(field[i])
        summary = torch.cat((delta.mean(0),delta.amax(0))).mul(1000).log1p()
        age = [float(observed),math.log1p(scene["elapsed"] or 0.),
               scene["predicted_change"],math.asinh(scene["score"] or 0.),
               math.asinh(scene["revision_nats"] or 0.)]
        rows.append(torch.cat((summary,torch.tensor(age))))
    return torch.stack(rows)


class TimedView(TrainingView):
    def __init__(self,trace,bank):
        super().__init__(trace,bank)
        self.world["change"] = innovations(trace,self.bindings)
        self.layout = TemporalLayout(**vars(self.layout),physical_size=self.world["slots"].size(1)+2,
                                     episode_size=self.content.size(1))


@dataclass(frozen=True)
class TemporalLayout(Layout):
    physical_size: int = 9
    episode_size: int = 5


class Conditional(Link):
    def __init__(self,c):
        super().__init__(c)
        self.physical_size = c.physical_size
        self.episode_size = c.episode_size
        d = c.width
        self.spatial = nn.Linear(d,2*d,bias=False)
        self.motion = nn.Sequential(nn.Linear(2*c.field+5,d),nn.SiLU(),nn.Linear(d,d))
        self.physical = nn.Linear(d,2*d,bias=False)
        self.age = nn.Parameter(torch.empty(1,c.recent+1,d))
        nn.init.normal_(self.age,std=.2)
        self.interaction = nn.Linear(d,d,bias=False)

    def observe(self,field,slots,belief,change):
        spatial = self.field(field)
        k,v = self.spatial(normalize(spatial)).chunk(2,-1)
        physical = self.slot(slots)
        objects = physical+cross(physical,k,v,self.c.heads)
        return torch.cat((objects,self.belief(belief.softmax(-1))[:,None],
                          self.motion(change)[:,None]),1)

    def project(self,field,slots,belief,content,change,**kwargs):
        return self.integrate(self.observe(field,slots,belief,change),content,**kwargs)

    def read(self,hidden,bank):
        if hidden.ndim!=3 or bank.ndim!=3 or bank.shape[0]!=hidden.shape[0]:
            raise ValueError("one state per sequence")
        # Select the boundary from the declared geometry, never the topic.
        original = bank[:,:self.physical_size]
        memory = bank[:,self.physical_size:]
        if memory.size(1)<1+self.c.recent*self.episode_size:
            raise ValueError("incomplete episode memory")
        queries = self.query(normalize(hidden))
        k,v = self.physical(normalize(original)).chunk(2,-1)
        world = cross(queries,k,v,self.c.heads)
        address = queries+self.interaction(world)
        content = normalize(memory)
        positions = torch.cat((self.age[:,:1],self.age[:,1:].repeat_interleave(
            self.episode_size,dim=1)),1)
        extra = content.size(1)-positions.size(1)
        positions = torch.cat((positions,positions.new_zeros(1,extra,positions.size(-1))),1)
        recalled = cross(address,self.keys(content)+positions,self.values(content),self.c.heads)
        u = torch.cat((recalled,recalled*world,recalled*queries),-1)
        mixture = self.route(u).softmax(-1)
        code = self.reduce(u).unflatten(-1,(self.c.experts,self.c.rank))
        z = (torch.nn.functional.silu(code)*mixture.unsqueeze(-1)).flatten(-2)
        shift = z@self.adapt.flatten(0,1)
        scale = hidden.float().square().mean(-1,keepdim=True).sqrt().detach()
        return (hidden.float()+shift*scale).to(hidden.dtype)
