"""A recurrent predictive state over sets of sensory measurements.

No software identifiers, object classes, question types, or enumerated future
outcomes. One proposal may be scored against many different observations.
Only a committed physical receipt advances the state at the caller boundary.
"""
from dataclasses import dataclass
import math

import torch
from torch import Tensor,nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Spec:
    features: int = 26     # first two coordinates locate the measurement
    action: int = 7        # first two coordinates locate the physical intervention
    response: int = 6      # soft change and continuous differences
    width: int = 32
    slots: int = 6
    branches: int = 4
    neighbors: int = 3
    evidence: float = 16.  # composite scores temper spatially correlated observations
    memory: int = 0        # number of columns in the shared fast matrix

    def __post_init__(self):
        if (min(self.action,self.response,self.features)<2 or self.width<4 or self.slots<0
                or min(self.branches,self.neighbors)<1 or self.evidence<=0 or self.memory<0):
            raise ValueError("invalid predictive state specification")


@dataclass(frozen=True)
class State:
    field: Tensor
    background: Tensor
    objects: Tensor
    belief: Tensor
    fast: Tensor | None = None


@dataclass(frozen=True)
class Comparison:
    # A composite predictive log score, not the log mass of a raw picture.
    score: Tensor
    posterior: Tensor
    information: Tensor
    branch_scores: Tensor


@dataclass(frozen=True)
class Prediction:
    log_prior: Tensor       # B x hypotheses
    activity: Tensor        # B x hypotheses x points
    center: Tensor          # B x hypotheses x points x continuous responses
    scale: Tensor
    motor: Tensor

    def mean(self):
        marks = torch.cat([self.activity.sigmoid().unsqueeze(-1),self.center],-1)
        return (self.log_prior.exp()[...,None,None]*marks).sum(1)

    def local_scores(self,observation,weight):
        """Each observation has its own sensor coverage. Unseen is not zero."""
        if observation.shape!=weight.shape or observation.shape[-1]!=self.center.size(-1)+1:
            raise ValueError("incompatible measurement")
        if observation.ndim!=3 or observation.shape[:2]!=self.activity[:,0].shape:
            raise ValueError("wrong measurement points")
        event = observation[:,None,:,0].expand_as(self.activity)
        active = -F.binary_cross_entropy_with_logits(self.activity,event,reduction="none")
        # Student t with three degrees of freedom keeps accidental mismatches finite.
        z = (observation[:,None,:,1:]-self.center)/self.scale
        lp = math.log(2/(math.pi*math.sqrt(3)))-self.scale.log()-2*torch.log1p(z.square()/3)
        values = torch.cat([active.unsqueeze(-1),lp],-1)
        return (values*weight[:,None]).sum(-1)

    def compare(self,observation,weight,evidence):
        local = self.local_scores(observation,weight)
        covered = weight.amax(-1).sum(-1,keepdim=True).clamp_min(1)
        score = local.sum(-1)/covered
        samples = covered.clamp_max(evidence)
        joint = self.log_prior+samples*score
        log_total = torch.logsumexp(joint,dim=1)
        post = joint-log_total[:,None]
        info = (post.exp()*(post-self.log_prior)).sum(-1)
        return Comparison(log_total/samples.squeeze(1),post,info,score)

    def subset(self,indices):
        return Prediction(self.log_prior,self.activity.index_select(2,indices),
                          self.center.index_select(2,indices),self.scale.index_select(2,indices),self.motor)


def block(n,d):
    return nn.Sequential(nn.Linear(n,d),nn.SiLU(),nn.Linear(d,d))


class World(nn.Module):
    """Unordered measurements, competitive binding, shared messages and stochastic forecasts."""
    def __init__(self,c=Spec()):
        super().__init__()
        self.c = c
        d = c.width
        self.measure = block(c.features,d)
        self.motor = block(2*c.action+1,d)
        self.event = block(c.response*3,d)
        self.adapt = nn.Linear(d,d)
        self.combine = nn.GRUCell(d,d)
        self.start = nn.Parameter(torch.zeros(d))
        if c.slots:
            self.seeds = nn.Parameter(torch.randn(c.slots,d)*.28)
            self.keys = nn.Linear(d,d,bias=False)
            self.query = nn.Linear(d,d,bias=False)
            self.links = nn.Linear(d,d*3,bias=False)
            self.interact = nn.Linear(d,d)
            self.bind = nn.GRUCell(d,d)
            self.slot_norm = nn.LayerNorm(d)
            self.local = nn.Linear(d,d,bias=False)
        self.where = block(4,d)
        self.context = block(3*d,d)
        self.coupling = nn.Linear(d,d)
        self.hypotheses = nn.Parameter(torch.randn(c.branches,d)*.30)
        self.mode = nn.Linear(d,d)
        self.hazard = nn.Linear(d,1)
        nn.init.constant_(self.hazard.bias,-3.)
        self.response = nn.Sequential(nn.SiLU(),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,2*c.response-1))
        self.background_norm = nn.LayerNorm(d)
        if c.memory:
            self.write_key = nn.Linear(c.action,c.memory,bias=False)
            self.rate = nn.Linear(d+2*c.response,2*c.response)
            self.read_gate = nn.Linear(d,c.response)
            nn.init.zeros_(self.read_gate.bias)

    def address(self,motor):
        return F.normalize(self.write_key(motor),dim=-1,eps=1.e-4)

    def plasticity(self,fast,motor,command,observed,weight,elapsed):
        """Gated normalized delta update on every measured channel, with no effect classes."""
        mass = weight.sum(1)
        value = observed.sum(1)/mass.clamp_min(1.e-6)
        available = mass/weight.shape[1]
        key = self.address(motor)
        change = torch.cat([command,available,value.abs()],-1)
        forget,learn = self.rate(change).chunk(2,-1)
        alpha = torch.exp(-elapsed[:,None]*F.softplus(forget))
        beta = learn.sigmoid()*(available*32).clamp_max(1)
        retained = fast*alpha.unsqueeze(2)
        innovation = value-(retained@key.unsqueeze(2)).squeeze(2)
        return retained+(beta*innovation).unsqueeze(2)*key.unsqueeze(1)

    def command(self,motor,seconds):
        if motor.ndim!=2 or motor.size(1)!=self.c.action or seconds.shape!=(len(motor),):
            raise ValueError("one raw motor and time horizon per world")
        return self.motor(torch.cat([motor,motor.abs(),torch.log1p(seconds[:,None])],-1))

    def associate(self,tokens,slots):
        # Soft competition is over memory, not across measurement locations.
        keys = self.keys(tokens)
        queries = self.query(self.slot_norm(slots))
        return (keys@queries.transpose(1,2)/math.sqrt(self.c.width)).softmax(-1)

    def messages(self,slots):
        q,k,v = self.links(self.slot_norm(slots)).chunk(3,-1)
        rel = q@k.transpose(1,2)/math.sqrt(self.c.width)
        if self.c.neighbors<slots.size(1):
            threshold = rel.topk(self.c.neighbors,dim=-1).values[..., -1:]
            rel = rel.masked_fill(rel<threshold,-torch.inf)
        return self.interact(rel.softmax(-1)@v)

    def absorb(self,field,background,slots,belief,innovation,fast=None):
        encoded = self.measure(field)
        signal = encoded if innovation is None else encoded+innovation
        if self.c.slots:
            links = self.associate(encoded,slots).transpose(1,2)
            local = (links@signal)/links.sum(2,keepdim=True).clamp_min(1.e-6)
            proposal = local+self.messages(slots)
            slots = self.bind(proposal.flatten(0,1),slots.flatten(0,1)).reshape_as(slots)
        present = signal.mean(1)
        background = self.combine(present,background)
        return State(field,background,slots,belief,fast)

    def begin(self,field):
        if field.ndim!=3 or field.shape[1]<1 or field.shape[-1]!=self.c.features:
            raise ValueError("a nonempty sensory field is required")
        b = len(field)
        s = (self.seeds.expand(b,-1,-1) if self.c.slots else field.new_empty(b,0,self.c.width))
        belief = field.new_full((b,self.c.branches),-math.log(self.c.branches))
        f = field.new_zeros(b,self.c.response,self.c.memory) if self.c.memory else None
        return self.absorb(field,self.start.expand(b,-1),s,belief,None,f)

    def forecast(self,state,motor,horizon,at=None):
        """Read-only. No observed results, realized duration or future labels here."""
        field = state.field
        action = self.command(motor,horizon)
        relative = field[:,:,:2]-motor[:,None,:2]
        encoded = self.measure(field)
        nearby = (-32*relative.square().sum(-1)).softmax(1).unsqueeze(1)
        focus = (nearby@encoded).squeeze(1)
        attached = None
        if self.c.slots:
            links = self.associate(encoded,state.objects)
            linked = state.objects+self.messages(state.objects)
            attached = links@self.local(linked)
            focus = focus+(nearby@attached).squeeze(1)
        if at is not None:
            encoded,relative = [x.index_select(1,at) for x in (encoded,relative)]
            if attached is not None:
                attached = attached.index_select(1,at)
        offset = self.where(torch.cat([relative,relative.abs()],-1))
        local = encoded+offset
        if attached is not None:
            local = local+attached
        history = self.background_norm(state.background)
        context = self.context(torch.cat([history,action,focus],1))
        # A shared motor-response interaction for every currently plausible explanation.
        modes = self.hypotheses.unsqueeze(0)+history.unsqueeze(1)
        code = modes*(1+self.coupling(action)[:,None])
        condition = context[:,None]+self.mode(code)
        values = self.response(local[:,None]+condition[:,:,None])
        center,spread = values[...,1:].chunk(2,-1)
        activity = values[...,0]
        if self.c.memory:
            recalled = (state.fast@self.address(motor).unsqueeze(2)).squeeze(2)
            response = self.read_gate(local).sigmoid()*recalled[:,None,:]
            activity = activity+response[:,None,:,0]
            center = center+response[:,None,:,1:]
        scale = F.softplus(spread-2)+.028
        reset = self.hazard(context).sigmoid()
        weights = state.belief.exp()*(1-reset)+reset/self.c.branches
        return Prediction(weights.clamp_min(1.e-12).log(),activity,center,scale,motor)

    def learn(self,state,prediction,reading,mask,next_field,elapsed,*,write=True):
        """One posterior update. Prediction points must refer to the original field."""
        if (prediction.activity.size(2)!=state.field.size(1) or next_field.ndim!=3
                or next_field.shape[-1]!=self.c.features or next_field.size(1)==0):
            raise ValueError("a full committed step is required")
        comparison = prediction.compare(reading,mask,self.c.evidence)
        command = self.command(prediction.motor,elapsed)
        observed = reading*mask
        difference = observed-prediction.mean()*mask
        local = self.event(torch.cat([observed,mask,difference],dim=2))
        effect = local*(1+self.adapt(command)[:,None])+command[:,None]
        if next_field.size(1)!=effect.size(1):
            # No implicit object identity when the sampling lattice changes.
            effect = effect.mean(1,keepdim=True)
        fast = state.fast
        if self.c.memory and write:
            fast = self.plasticity(fast,prediction.motor,command,observed,mask,elapsed)
        updated = self.absorb(next_field,state.background,state.objects,comparison.posterior,effect,fast)
        return updated,comparison
