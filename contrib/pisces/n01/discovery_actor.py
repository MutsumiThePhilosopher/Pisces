"""The actor receives only text, observed replies and a local two-query desk.

No configuration ID, future requests, examiner labels or instructor query
is present. A latent question is an index into the open menu plus two
forecasted posterior vectors. Only the selected answer changes a belief.
"""
from dataclasses import dataclass

import torch

from .discovery import Belief, Experience, entropy, gain, likelihood, strings


@dataclass(frozen=True)
class Options:
    prior: torch.Tensor
    recent: torch.Tensor
    options: torch.Tensor
    received: tuple


@dataclass(frozen=True)
class Selection:
    channel: int
    slot: int
    expected: float
    probability: float
    info: float
    found: bool


@dataclass(frozen=True)
class Account:
    mass: torch.Tensor
    last_surprise: tuple
    trace: tuple


@torch.no_grad()
def impressions(model, tokenizer, scale, samples):
    estimates = []
    for i in range(0,len(samples),192):
        ids = strings(samples[i:i+192],tokenizer)
        estimates.append(likelihood(model(ids),temperature=scale))
    return torch.cat(estimates,0)


def describe(visible, receipts, predict):
    x = [p for w in visible for p in (*w.past,*w.recent,*w.options)]
    forecasts = predict(x)
    states = []
    at = 0
    for menu,pair in zip(visible,receipts,strict=True):
        a,b,c = len(menu.past),len(menu.recent),len(menu.options)
        if len(pair)!=2 or len(pair[0])!=a or len(pair[1])!=b or not c:
            raise ValueError("unpaired experience")
        prior,recent,options = forecasts[at:at+a+b+c].split((a,b,c))
        states.append(Options(prior,recent,options,pair))
        at += a+b+c
    if len(forecasts)!=at:
        raise ValueError("unexpected impression channel")
    return tuple(states)


def recollect(inputs,drift,use_history=True):
    beliefs = []
    for block in inputs:
        model = Belief(block.options.size(1),drift=drift)
        if use_history:
            for j,(row,value) in enumerate(zip(block.prior,block.received[0],strict=True),1):
                model.observe(Experience(j,row,value))
            # Uncertainty increases at a normal workspace reopen, whether
            # the real setting has changed or not.
            model.uncertain()
            for j,(row,value) in enumerate(zip(block.recent,block.received[1],strict=True),1):
                model.observe(Experience(100+j,row,value))
        beliefs.append(model)
    return beliefs


def allocate(inputs, beliefs, used, strategy, rng):
    rows = []
    stats = []
    for channel,(menu,model) in enumerate(zip(inputs,beliefs,strict=True)):
        prob,info,benefit = gain(model.mass,menu.options)
        if strategy=="variance":
            score = benefit
        elif strategy=="information":
            score = info
        elif strategy=="entropy":
            score = entropy(prob)
        elif strategy=="surprise":
            score = model.surprise+.0001*entropy(prob)
        elif strategy=="random":
            score = torch.tensor([rng.random() for _ in prob])
        else:
            raise ValueError("unknown strategy")
        for slot in range(len(score)):
            if (channel,slot) not in used:
                rows.append((channel,slot,float(score[slot])))
                stats.append((float(prob[slot]),float(info[slot])))
    if not rows:
        return None
    best = max(range(len(rows)),key=lambda k:rows[k][2])
    return (*rows[best],*stats[best])


def free_time(inputs, press, rng, *, strategy="variance", cost=.002, budget=2, drift=.18,
              history=True, misbind=False, frozen=False):
    if not 0<=budget<=2 or not 0<=cost<=1.:
        raise ValueError("unsupported resource limits")
    beliefs = recollect(inputs,drift,history)
    surprise = tuple(model.surprise for model in beliefs)
    used,trace = set(),[]
    for turn in range(budget):
        decision = allocate(inputs,beliefs,used,strategy,rng)
        if decision is None or decision[2]<cost:
            break
        channel,slot,value,p,info = decision
        actual = press(channel,slot)
        used.add((channel,slot))
        trace.append(Selection(channel,slot,value,p,info,actual))
        menu = inputs[channel].options
        observed = menu[(slot+1)%len(menu) if misbind else slot]
        if not frozen:
            beliefs[channel].observe(Experience(1000+turn,observed,actual))
    return Account(torch.stack([m.mass for m in beliefs]),surprise,tuple(trace))


def decide(mass,future):
    """Only after inquiry. Each pair offers two search expressions or neither."""
    if future.ndim!=3 or future.shape[::2]!=mass.shape or future.size(1)%2:
        raise ValueError("two alternatives per choice")
    p = (future*mass[:,None]).sum(-1).view(len(mass),-1,2)
    score,which = p.max(2)
    answer = torch.where(score>=.5,which,2)
    return p,answer.tolist()
