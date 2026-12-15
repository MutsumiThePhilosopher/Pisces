"""A reference-addressed variant of the conditional interface.

An explicit occurrence has its own write cells. Neighbouring episodes are
carried by the recurrent state, not substituted for the referenced one.
Feature statistics are estimated on the training prefix only, then frozen
with the adapter. Qwen activations are not token ids or retrieval labels.
"""
from dataclasses import replace

import torch
from torch import nn

from .grounded_link import Conditional,TimedView
from .state_link import cross,normalize


class ReferencedView(TimedView):
    def __init__(self,trace,bank):
        super().__init__(trace,bank)
        self.layout = replace(self.layout,recent=1)


def moments(x):
    flat = x.reshape(-1,x.size(-1)).float()
    center = flat.mean(0)
    variance = flat.var(0,unbiased=False)
    scale = (variance+variance.mean()*.04+1.e-6).rsqrt()
    return center,scale


class Referenced(Conditional):
    def __init__(self,c):
        super().__init__(c)
        if c.recent!=1:
            raise ValueError("a single reference is required")
        self.semantic = nn.GELU()
        self.mix = nn.Linear(2*c.width,c.width,bias=False)
        for key,n in (("cue",c.hidden),("speech",c.hidden),("change",2*c.field+5),
                      ("slot",c.slot),("field",c.field)):
            self.register_buffer(key+"_mean",torch.zeros(n))
            self.register_buffer(key+"_scale",torch.ones(n))

    @torch.no_grad()
    def fit_basis(self,data,end):
        if not 0<end<=len(data):
            raise ValueError("fit a past prefix only")
        cue = data.cue[:end][data.labels[:end]>=0]
        def keep(key,x):
            center,scale = moments(x)
            getattr(self,key+"_mean").copy_(center)
            getattr(self,key+"_scale").copy_(scale)
        keep("cue",normalize(cue))
        keep("speech",normalize(data.content[:end]))
        for name in ("change","slot","field"):
            keep(name,data.world["slots" if name=="slot" else name][:end])

    def basis(self,key,x):
        v = (x.float()-getattr(self,key+"_mean"))*getattr(self,key+"_scale")
        return v

    def observe(self,field,slots,belief,change):
        return super().observe(self.basis("field",field),self.basis("slot",slots),
                               belief,self.basis("change",change))

    def propose(self,sensory,content):
        code = self.write(self.basis("speech",normalize(content)))
        k,v = self.bind(normalize(sensory)).chunk(2,-1)
        world = cross(code,k,v,self.c.heads)
        return code+self.stamp(torch.cat((code,world,code*world),-1))

    def read(self,hidden,bank):
        physical = bank[:,:self.physical_size]
        recurrent = bank[:,self.physical_size:self.physical_size+1]
        items = bank[:,self.physical_size+1:]
        if items.size(1)<self.episode_size:
            raise ValueError("missing referenced content")
        q = self.query(self.basis("cue",normalize(hidden)))
        k,v = self.physical(normalize(physical)).chunk(2,-1)
        world = cross(q,k,v,self.c.heads)
        address = q+self.interaction(world)
        written = normalize(items)
        # Distinct occurrence and temporal paths. Relative importance is learned.
        current = cross(address,self.keys(written),self.values(written),self.c.heads)
        past = self.values(normalize(recurrent)).expand_as(current)
        weight = (address@self.age.transpose(1,2)/self.c.width**.5).softmax(-1)
        value = self.mix(torch.cat((weight[:,:,0:1]*current,weight[:,:,1:2]*past),-1))
        inputs = torch.cat((value,value*world,value*q),-1)
        routing = self.route(inputs).softmax(-1)
        code = self.reduce(inputs).unflatten(-1,(self.c.experts,self.c.rank))
        signal = (self.semantic(code)*routing.unsqueeze(-1)).flatten(-2)
        scale = hidden.float().square().mean(-1,keepdim=True).sqrt().detach()
        return (hidden.float()+(signal@self.adapt.flatten(0,1))*scale).to(hidden.dtype)
