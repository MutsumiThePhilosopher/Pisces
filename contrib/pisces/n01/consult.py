"""Calibrated one-step planning under missing observations and service delays.

Hypothesis H is whether the current calendar action is well founded. A
successful observation is summarized by whether acting on it would alter
the proposal. The planner estimates the conditional utility of the change
before seeing any answer. A switch still needs an actual, timely receipt.
"""
from dataclasses import dataclass
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .service import Status


def entropy(p):
    return -(p*p.clamp_min(1.e-8).log()).sum(-1)


def bernoulli(p):
    return entropy(torch.stack((p,1-p),-1))


class Observed(NamedTuple):
    uncertainty: torch.Tensor
    time: torch.Tensor
    permitted: torch.Tensor

    def subset(self,index):
        return Observed(*(x[index] for x in self))


class Experience(NamedTuple):
    correct: torch.Tensor
    status: torch.Tensor
    delay: torch.Tensor
    changed: torch.Tensor
    alternative: torch.Tensor

    def subset(self,index):
        return Experience(*(x[index] for x in self))


class Raw(NamedTuple):
    validity: torch.Tensor
    status: torch.Tensor
    duration: torch.Tensor
    conditional: torch.Tensor


class Belief(NamedTuple):
    prior: torch.Tensor
    status: torch.Tensor
    seconds: torch.Tensor
    agreement: torch.Tensor
    # [P(change | H=0), P(change | H=1), P(new right | H=0,change)]
    conditional: torch.Tensor

    def permute_tools(self):
        return Belief(self.prior,*(x.flip(1) for x in self[1:]))


class Intent(NamedTuple):
    route: torch.Tensor
    adopt_if_changed: torch.Tensor
    information: torch.Tensor
    improvement: torch.Tensor
    expense: torch.Tensor
    benefit: torch.Tensor


@dataclass(frozen=True)
class Cost:
    press: tuple = (.055,.095)
    delay: float = .05
    epistemic: float = .10

    def __post_init__(self):
        if len(self.press)!=2 or not all(math.isfinite(x) and x>=0 for x in (*self.press,self.delay,self.epistemic)):
            raise ValueError("cost and information coefficients must be finite and nonnegative")

    def actual(self,route,elapsed):
        return elapsed.new_tensor((0.,*self.press))[route]+elapsed*self.delay


def perceive(net,state,q,window_seconds,meters):
    """Summaries of model uncertainty and measured coverage, without truth."""
    raw = net(state,q)
    context = raw.context[:,0]
    wp = raw.word[:,0].softmax(-1)
    pp = raw.policy[:,0].softmax(-1)
    z = raw.forecast[:,0].sigmoid()
    weights = raw.scores[:,0].softmax(-1)
    available = state[:,:,-1]
    sims = raw.similarities[:,0]
    weighted = (weights[:,:,None]*sims).sum(1)
    peak = sims.masked_fill(~available[:,:,None].bool(),-1.e3).max(1).values
    coverage = torch.log1p(window_seconds.float())/10.
    inputs = torch.stack((wp.max(-1).values,entropy(wp),pp.max(-1).values,entropy(pp),
                          z.max(-1).values,bernoulli(z).sum(-1),weights.max(-1).values,
                          entropy(weights),weights.topk(2).values[:,1],pp[:,-1],
                          available.sum(1)/net.c.slots,coverage),1)
    evidence = torch.cat((inputs,weighted,peak),1)
    timing = context.new_tensor([[math.log(m.last_rtt),math.log(m.timeout),
                                  math.log1p(m.sync_age)/10.] for m in meters])
    permit = torch.tensor([m.permitted for m in meters],dtype=torch.bool,device=context.device)
    return context,Observed(evidence,timing,permit)


class Forecaster(nn.Module):
    def __init__(self,dimensions,h=48):
        super().__init__()
        self.d = dimensions
        def mlp(n,m):
            return nn.Sequential(nn.Linear(n,h),nn.SiLU(),nn.Linear(h,h),nn.SiLU(),nn.Linear(h,m))
        self.trust = mlp(dimensions,1)
        self.service = mlp(5,5)
        self.response = mlp(dimensions+5,3)

    def forward(self,view):
        n = len(view.time)
        one_hot = torch.eye(2,device=view.time.device).expand(n,-1,-1)
        t = torch.cat((view.time[:,None,:].expand(-1,2,-1),one_hot),2)
        data = torch.cat((view.uncertainty[:,None,:].expand(-1,2,-1),t),2)
        port = self.service(t)
        return Raw(self.trust(view.uncertainty).squeeze(1),port[:,:,:4],port[:,:,4],self.response(data))


def expected(raw,view):
    if not all(torch.isfinite(v).all() for v in raw):
        raise ValueError("invalid forecast")
    prior = raw.validity.sigmoid()
    # A pre-existing revocation is an execution constraint. No request
    # could have been initiated. Other status categories are learned.
    status = raw.status.softmax(-1)
    absent = torch.zeros_like(status)
    absent[:,:,Status.NOT_STARTED] = 1.
    p = torch.where(view.permitted[:,:,None],status,absent)
    deadline = view.time[:,1:2].exp()
    seconds = raw.duration.sigmoid()*deadline*view.permitted
    prob = raw.conditional.sigmoid()
    same = 1.-(prior[:,None]*prob[:,:,1]+(1-prior[:,None])*prob[:,:,0])
    return Belief(prior,p,seconds,same,prob)


def loss_terms(raw,view,truth):
    mask = view.permitted
    has_result = truth.status==Status.RETURNED
    wrong = ~truth.correct[:,None]
    change = truth.changed
    def average(t,active):
        return (t*active).sum()/active.sum().clamp_min(1)
    def binary(logits,y):
        return F.binary_cross_entropy_with_logits(logits,y.float(),reduction="none")
    validity = binary(raw.validity,truth.correct).mean()
    status = average(F.cross_entropy(raw.status.transpose(1,2),truth.status,reduction="none"),mask)
    delay = average((raw.duration.sigmoid()-truth.delay/view.time[:,1:2].exp()).square(),mask)
    observed = torch.where(wrong,raw.conditional[:,:,0],raw.conditional[:,:,1])
    changed = average(binary(observed,change),has_result)
    replacement = average(binary(raw.conditional[:,:,2],truth.alternative),has_result&change&wrong)
    return torch.stack([validity,status,delay,changed,replacement])


def plan(belief,permitted,cost=Cost()):
    if (not all(torch.isfinite(x).all() for x in belief) or
            not all(((x>=0)&(x<=1)).all() for x in (belief.prior,belief.status,belief.conditional)) or
            not torch.allclose(belief.status.sum(-1),torch.ones_like(belief.seconds),atol=1.e-5)
            or not (belief.seconds>=0).all() or permitted.dtype!=torch.bool):
        raise ValueError("invalid probabilities, delays or authority")
    old = belief.prior[:,None]
    q0,q1,good = belief.conditional.unbind(-1)
    offered = belief.status[:,:,Status.RETURNED]
    # The status process is conditionally independent of H in this simulator.
    # Reduce uncertainty only when an actual response could be observed.
    different = old*q1+(1-old)*q0
    info = offered*(bernoulli(different)-old*bernoulli(q1)-(1-old)*bernoulli(q0)).clamp_min(0)
    gain = offered*((1-old)*q0*good-old*q1)
    fees = belief.seconds.new_tensor(cost.press)+cost.delay*belief.seconds
    benefits = gain.clamp_min(0)+cost.epistemic*info-fees
    eligible = benefits.masked_fill(~permitted,-torch.inf)
    with_direct = torch.cat([torch.zeros_like(eligible[:,:1]),eligible],1)
    return Intent(with_direct.argmax(1),(gain>0)&permitted,info,gain,fees,benefits)


def revise(context,proposal,status,changed,approved):
    """No silent change on a timeout, duplicate or rejected operation."""
    if (proposal.shape!=context.shape or status.shape!=context.shape[:1] or
            changed.dtype!=torch.bool or approved.dtype!=torch.bool or
            approved.shape!=status.shape or changed.shape!=status.shape):
        raise ValueError("misaligned decision")
    switch = (status==Status.RETURNED)&changed&approved
    return torch.where(switch[:,None],proposal,context),switch
