"""Relation-conditioned recall inside the shared recurrent sensorimotor model.

Learn how much a past position still means by comparing the *present* view
at all remembered contacts with their previous appearances. No candidate
set, target image, current application's identity, or examiner correspondence
is an input. Node order has no meaning; age is an explicit measurement.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from . import recall,world


@dataclass(frozen=True)
class Spec:
    width: int = 48
    layers: int = 2
    heads: int = 3
    neighbors: int = 4
    workspace: int = 2
    joint: bool = True
    spatial: bool = True
    look_back: bool = True

    def __post_init__(self):
        if (not 8<=self.width<=512 or not 1<=self.heads<=16 or self.width%self.heads
                or not 0<=self.layers<=8 or not 1<=self.neighbors<=64 or not 1<=self.workspace<=16):
            raise ValueError("unsupported relation capacity")


def measurements(index,state,motor,horizon):
    """Inputs available before the action, including visible changes at other past contacts."""
    b,n,_ = state.commands.shape
    d = state.field
    points = torch.cat((motor[:,None],state.commands),1)
    batch = d[:,None].expand(-1,n+1,-1,-1).flatten(0,1)
    patches = recall.keyhole(batch,points.flatten(0,1))
    descriptors = index.encode(patches).unflatten(0,(b,n+1))
    current = recall.compress(d,index.c.side)
    # Distances between effects are directly available from the same bounded memory.
    images = torch.cat([current[:,None],state.effects],1)[:,:,:,3:].flatten(2)
    distance = torch.cdist(images,images,p=1)/images.size(2)
    age = torch.arange(n,0,-1,device=d.device,dtype=d.dtype)/index.c.size
    return dict(query=descriptors[:,0],now=descriptors[:,1:],old=state.keys,
                action=motor,past=state.commands,age=age.expand(b,-1),
                change=distance[:,1:,0],separation=distance[:,1:,1:],
                background=state.background,seconds=horizon,
                present=torch.ones(b,n,dtype=torch.bool,device=d.device))


def features(data,c):
    old,now = data["old"],data["now"]
    query = data["query"][:,None]
    past = data["past"]
    cur = data["action"][:,None].expand_as(past)
    age = data["age"]
    offset = cur[:,:,:2]-past[:,:,:2]
    delta = past[:,:,None,:2]-past[:,None,:,:2]
    if not c.spatial:
        offset,delta = torch.zeros_like(offset),torch.zeros_like(delta)
    if not c.look_back:
        now = torch.zeros_like(now)
    dot = lambda a,b:(a*b).sum(-1)
    sim = dot(query,old)
    geometry = torch.stack([sim,dot(query,now),dot(now,old),offset.square().sum(-1),
                            age,10.*data["change"],torch.log1p(data["seconds"])[:,None].expand_as(age)],-1)
    nodes = torch.cat([cur[:,:,2:],past[:,:,2:],offset,offset.abs(),geometry],-1)
    link = old@now.transpose(1,2)
    pair = torch.stack([old@old.transpose(1,2),link,link.transpose(1,2),now@now.transpose(1,2),
                        10.*data["separation"],age[:,:,None]-age[:,None]],-1)
    return nodes,torch.cat([delta,pair],-1),sim


class Layer(nn.Module):
    """Gated sparse messages between remembered events and read-only work queries."""
    def __init__(self,c):
        super().__init__()
        self.c = c
        d = c.width
        self.normalize = nn.LayerNorm(d)
        self.qkv = nn.Linear(d,3*d,bias=False)
        self.relations = nn.Sequential(nn.Linear(8,24),nn.SiLU(),nn.Linear(24,2*c.heads,bias=False))
        self.out = nn.Linear(d,d)
        self.gate = nn.Linear(2*d,d)
        self.ff = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.SiLU(),nn.Linear(2*d,d))

    def forward(self,x,edges,mask):
        b,m,d = x.shape
        h,k,w = self.c.heads,self.c.neighbors,self.c.workspace
        proj = self.qkv(self.normalize(x)).view(b,m,3,h,d//h)
        q,key,value = proj.permute(2,0,3,1,4)
        bias,edge_weight = self.relations(edges).permute(0,3,1,2).chunk(2,1)
        rel = (q@key.transpose(-1,-2))/math.sqrt(d//h)
        bias = F.pad(bias,(w,0,w,0))
        rel = (rel+bias).masked_fill(~mask[:,None,None,:],-torch.inf)
        # All work queries may read the set. Other nodes keep the strongest
        # neighbors, ties included, plus a path through the shared workspace.
        if k<m-w:
            local = rel[:,:,w:,w:]
            threshold = local.topk(k,-1).values[...,-1:]
            rel = rel.masked_fill(F.pad(local<threshold,(w,0,w,0)), -torch.inf)
        gain = 1+F.pad(edge_weight.tanh(),(w,0,w,0))
        sent = ((rel.softmax(-1)*gain)@value).transpose(1,2).reshape(b,m,d)
        update = self.out(sent)
        mixed = x+self.gate(torch.cat((x,update),-1)).sigmoid()*update
        return mixed+self.ff(mixed)


class Graph(nn.Module):
    def __init__(self,c,background):
        super().__init__()
        self.c = c
        d = c.width
        self.embed = nn.Sequential(nn.Linear(21,d),nn.SiLU(),nn.Linear(d,d))
        self.work = nn.Parameter(torch.randn(c.workspace,d)/math.sqrt(d))
        self.context = nn.Linear(background,d)
        self.layers = nn.ModuleList(Layer(c) for _ in range(c.layers))
        self.grade = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
        self.temperature = nn.Parameter(torch.tensor(2.))
        self.bias = nn.Parameter(torch.tensor(-5.))

    def forward(self,data):
        nodes,edges,sim = features(data,self.c)
        w = self.c.workspace
        valid = F.pad(data["present"],(w,0),value=True)
        context = self.work[None]+self.context(data["background"])[:,None]
        x = torch.cat((context,self.embed(nodes)),1)
        for layer in self.layers:
            x = layer(x,edges,valid)
        scores = self.grade(x).squeeze(-1)
        memory = scores[:,w:]+self.bias+sim*self.temperature.clamp(-4,4).exp()
        memory = memory.masked_fill(~data["present"],-torch.inf)
        return torch.cat([scores[:,:1],memory],1).log_softmax(1)


def factor_motion(base,alternatives,mass):
    """Every recalled appearance keeps the original conditional motion law.

    Avoid replacing multimodal motion with a single moment-matched estimate.
    The first block is the complete recurrent prediction, as required by
    recall.World.learn when updating the recurrent state on the true receipt.
    """
    b,k = base.log_prior.shape
    n = mass.size(1)-1
    def cross(x):
        return x[:,k:,None].expand(-1,-1,k,*x.shape[2:]).flatten(1,2)
    def together(original,all_parts):
        motion = original[:,None,:,:,:2].expand(-1,n,-1,-1,-1).flatten(1,2)
        new = torch.cat([motion,cross(all_parts)[...,2:]],-1)
        return torch.cat([original,new],1)
    prior = (mass[:,:,None]+base.log_prior[:,None,:]).reshape(b,(n+1)*k)
    return world.Prediction(prior.log_softmax(1),torch.cat([base.activity,cross(alternatives.activity)],1),
                            together(base.center,alternatives.center),
                            together(base.scale,alternatives.scale),base.motor)


class World(recall.World):
    """Continue to use the same state, history, correction, and action API."""
    def __init__(self,base,spec=recall.Spec(),relations=Spec()):
        super().__init__(base,spec)
        self.graph = Graph(relations,base.c.width)

    def merge(self,base,mass,state):
        current = recall.compress(state.field,self.index.c.side)
        alt = self.index.alternatives(base,mass,current,state.effects)
        if not self.graph.c.joint:
            return alt
        return factor_motion(base,alt,mass)

    def forecast(self,state,motor,horizon):
        base = self.base.forecast(self.sensory(state),motor,horizon)
        if state.keys is None:
            return base
        data = measurements(self.index,state,motor,horizon)
        return self.merge(base,self.graph(data),state)
