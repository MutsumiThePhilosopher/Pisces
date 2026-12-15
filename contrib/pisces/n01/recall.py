"""An optional, bounded associative component of the shared action transition.

An entry is a revisable experience, not an object ID. A query competes for
previously useful interactions and an unmodelled alternative. The recalled
observation and the recurrent forecast enter one predictive distribution.
No lookup by program, label, class or event ID.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import optics,world


@dataclass(frozen=True)
class Spec:
    size: int = 8
    width: int = 48
    side: int = 5
    view: int = 26

    def __post_init__(self):
        if not 1<=self.size<=64 or not 4<=self.width<=256 or self.side not in (1,2,5,10) or self.view!=26:
            raise ValueError("unsupported memory budget")


@dataclass(frozen=True)
class State(world.State):
    # Persist a bounded experience window in the neural state. The last
    # camera field is separate from these compressed earlier predictions.
    keys: torch.Tensor | None = None
    effects: torch.Tensor | None = None
    commands: torch.Tensor | None = None


def expose(rgb):
    """The old 26 features plus a monochrome view of the same current frame."""
    visual = optics.expose(rgb)
    if visual.size(1)!=160 or rgb.shape[1:3]!=(100,160):
        raise ValueError("unsupported camera")
    mono = optics.raster(rgb,10).mean(1,keepdim=True)
    samples = F.unfold(mono,10,stride=10).transpose(1,2)
    return torch.cat((visual,samples),-1)


def keyhole(field,motor):
    """A fixed size, action-centred sample on the current camera. No UI parsing."""
    tiles = field[:,:,26:].transpose(1,2)
    gray = F.fold(tiles,(100,160),10,stride=10)
    y,x = torch.meshgrid(torch.arange(-6,6,device=gray.device),torch.arange(-12,12,device=gray.device),
                         indexing="ij")
    offsets = torch.stack((x/160,y/100),-1).to(field.dtype)
    grid = 2*(motor[:,None,None,:2]+offsets[None])-1
    pixels = F.grid_sample(gray,grid,mode="bilinear",padding_mode="border",align_corners=False)
    value = pixels-pixels.mean((2,3),keepdim=True)
    return value/(value.square().mean((2,3),keepdim=True)+.0001).sqrt()


def compress(field,side):
    mean = field[:,:,2:5]
    gray = field[:,:,26:].reshape(-1,1,10,10)
    reduced = F.avg_pool2d(gray,10//side).reshape(*mean.shape[:2],side*side)
    return torch.cat((mean,reduced),-1)


class Index(nn.Module):
    """Shared key encoder and addressability of an outcome, regardless of the application."""
    def __init__(self,spec):
        super().__init__()
        d = spec.width
        self.c = spec
        self.look = nn.Sequential(
            nn.Conv2d(1,12,3,padding=1),nn.SiLU(),nn.Conv2d(12,16,3,padding=1),
            nn.SiLU(),nn.AvgPool2d(2),nn.Conv2d(16,16,3,padding=1),nn.SiLU(),
            nn.AdaptiveAvgPool2d((2,6)),nn.Flatten(),nn.Linear(192,d))
        self.rank = nn.Sequential(nn.Linear(19,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1))
        self.temperature = nn.Parameter(torch.tensor(2.))
        self.offset = nn.Parameter(torch.tensor(-4.))
        self.residual = nn.Parameter(torch.tensor(-3.8))
        self.activity_scale = nn.Parameter(torch.tensor(3.7))

    def encode(self,view):
        return F.normalize(self.look(view),dim=-1,eps=1.e-6)

    def weights(self,query,action,keys,commands):
        b,n,_ = keys.shape
        current = action[:,None].expand(-1,n,-1)
        similarity = (query[:,None]*keys).sum(-1)
        delta = current-commands
        features = torch.cat((current[:,:,2:],commands[:,:,2:],delta.abs(),
                              similarity[:,:,None],(delta[:,:,:2].square().sum(-1,keepdim=True))),-1)
        score = self.rank(features).squeeze(-1)+similarity*self.temperature.clamp(-4,4).exp()+self.offset
        return torch.cat([score.new_zeros(b,1),score],1).log_softmax(1)

    def alternatives(self,base,scores,current,observed):
        """Observations predict future features. They never become current evidence by retrieval."""
        b,n,p,_ = observed.shape
        drift = (observed[:,:,:,:3]-current[:,None,:,:3]).clamp(-1,1)
        change = (observed[:,:,:,3:]-current[:,None,:,3:]).abs().mean(-1)
        rate = self.activity_scale.clamp(0,5).exp()
        activity = torch.logit((rate*change).clamp(.015,.985))
        # A stored view predicts appearance only. Reuse the recurrent motion
        # moments with their between-hypothesis uncertainty.
        motion = base.center[:,:,:,:2]
        support = base.log_prior.exp()[:,:,None,None]
        estimate = (motion*support).sum(1,keepdim=True)
        variance = (support*(3*base.scale[:,:,:,:2].square()+(motion-estimate).square())).sum(1,keepdim=True)
        estimate = estimate.expand(b,n,p,2)
        spread = (variance/3).clamp_min(1.e-6).sqrt().expand_as(estimate)
        drift_error = (.005+F.softplus(self.residual)).expand_as(drift)
        center = torch.cat((estimate,drift),-1)
        scale = torch.cat((spread,drift_error),-1)
        prior = torch.cat([base.log_prior+scores[:,:1],scores[:,1:]],1)
        return world.Prediction(prior,torch.cat([base.activity,activity],1),
                                torch.cat([base.center,center],1),torch.cat([base.scale,scale],1),base.motor)


class World(nn.Module):
    """Use the exact same World prediction, comparison, receipt, and retraction API."""
    expose = staticmethod(expose)

    def __init__(self,base,spec=Spec()):
        super().__init__()
        self.base = base
        self.c = base.c
        self.index = Index(spec)
        self.limit = spec.size

    def sensory(self,state):
        return world.State(state.field[:,:,:26],state.background,state.objects,state.belief,state.fast)

    def begin(self,field):
        if field.shape[1:]!=(160,126):
            raise ValueError("need a packed sensory field")
        base = self.base.begin(field[:,:,:26])
        return State(field,base.background,base.objects,base.belief,base.fast)

    def advance(self,field,base,old,key=None,action=None):
        def store(memory,row):
            if key is None:
                return memory
            return row[:,None] if memory is None else torch.cat([memory,row[:,None]],1)[:,-self.limit:]
        return State(field,base.background,base.objects,base.belief,base.fast,
                     store(old.keys,key),store(old.effects,compress(field,self.index.c.side) if key is not None else None),
                     store(old.commands,action))

    def passive(self,state,field):
        base = self.base.absorb(field[:,:,:26],state.background,state.objects,state.belief,None,state.fast)
        return self.advance(field,base,state)

    def forecast(self,state,motor,horizon):
        base = self.base.forecast(self.sensory(state),motor,horizon)
        if state.keys is None:
            return base
        descriptor = self.index.encode(keyhole(state.field,motor))
        mass = self.index.weights(descriptor,motor,state.keys,state.commands)
        return self.index.alternatives(base,mass,compress(state.field,self.index.c.side),state.effects)

    def learn(self,state,prediction,reading,mask,next_field,elapsed):
        if state.keys is None:
            base_pred = prediction
        else:
            # The recurrent component conditions on the same real receipt.
            # Remove only the outer mixing prior before its own update.
            n = self.c.branches
            base_pred = world.Prediction(prediction.log_prior[:,:n].log_softmax(1),prediction.activity[:,:n],
                                         prediction.center[:,:n],prediction.scale[:,:n],prediction.motor)
        base,_ = self.base.learn(self.sensory(state),base_pred,reading,mask,next_field[:,:,:26],elapsed)
        key = self.index.encode(keyhole(state.field,prediction.motor))
        post = self.advance(next_field,base,state,key,prediction.motor)
        return post,prediction.compare(reading,mask,self.c.evidence)

    def footprint(self,state):
        return sum(t.numel()*t.element_size() for t in (state.keys,state.effects,state.commands) if t is not None)
