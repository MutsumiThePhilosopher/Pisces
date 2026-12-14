"""Learning whose past predictions still hold, without receiving a setting ID.

One recurrent unit is reused across historical forecasters. Its input
contains probabilities, an observed outcome, a workspace reopen flag, and
the agreement of its peers. Neither order nor name identifies an engine.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .discovery import alternatives,entropy


class Options(NamedTuple):
    p: torch.Tensor
    yes: torch.Tensor
    no: torch.Tensor
    value: torch.Tensor
    info: torch.Tensor


def check(p):
    if p.ndim<2 or p.shape[-1]!=7 or not torch.isfinite(p).all() or not ((p>0)&(p<1)).all():
        raise ValueError("expected seven probability forecasts")


def scores(mass,pairs):
    """Expected rewards for two possible searches or skipping both.

    The miss estimate assumes independence *within* a candidate mechanism.
    This approximation is part of the experiment, not a property of glob.
    """
    if pairs.ndim!=3 or pairs.size(1)%2 or pairs.size(-1)!=mass.size(-1):
        raise ValueError("paired queries required")
    a,b = pairs[:,0::2],pairs[:,1::2]
    table = torch.stack((a,b,(1.-a)*(1.-b)),2)
    return torch.einsum("bsk,bjak->bsja",mass,table)


def use(mass,forecast,old=False):
    if mass.ndim!=1 or forecast.ndim!=2 or len(forecast)!=12:
        raise ValueError("six new pairs")
    reward = scores(mass[None,None],forecast[None])[0,0]
    if old:
        peak,i = reward[:,:2].max(1)
        choice = torch.where(peak>=.5,i,2)
    else:
        choice = reward.argmax(1)
    return reward[:,:2],choice.tolist()


def features(p,y,reopen):
    # Inputs below are all local to the present event.
    agreement = torch.where(y[...,None],p,1.-p)
    peer = agreement.mean(-1,keepdim=True)
    return torch.stack((p,agreement,agreement.log()/4.,agreement-peer,peer.expand_as(p),
                        reopen[...,None].expand_as(p).float(),y[...,None].expand_as(p).float()),-1)


class Filter(nn.Module):
    """This full history state contains seven vectors and no old queries."""
    def __init__(self,width=12):
        super().__init__()
        self.width = width
        self.step = nn.GRU(7,width,batch_first=True)
        self.weight = nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))

    def mass(self,state):
        return self.weight(state).squeeze(-1).softmax(-1)

    def read(self,p,y,reopen=True):
        if p.ndim!=3 or y.shape!=p.shape[:2] or y.dtype!=torch.bool or p.size(1)!=16:
            raise ValueError("one full observation stream")
        check(p)
        n,t,h = p.shape
        opening = torch.zeros_like(y)
        opening[:,14] = reopen
        sequence = features(p,y,opening).transpose(1,2).reshape(n*h,t,7)
        stream,_ = self.step(sequence)
        return stream.reshape(n,h,t,self.width).transpose(1,2).contiguous()

    def branch(self,old,q,reply):
        if old.shape!=(len(q),7,self.width) or q.ndim!=3 or q.size(-1)!=7 or reply.shape!=q.shape[:-1]:
            raise ValueError("a receipt must refer to this question")
        if reply.dtype!=torch.bool:
            raise ValueError("receipts must be Boolean")
        x = features(q,reply,torch.zeros_like(reply))
        hidden = old[:,None].expand(-1,q.size(1),-1,-1).reshape(1,-1,self.width).contiguous()
        out,_ = self.step(x.reshape(-1,1,7),hidden)
        return out.reshape(len(old),q.size(1),7,self.width)

    def loss(self,history,received,candidates,taken,answers,later,labels):
        # The first observation after the reopen can genuinely be ambiguous.
        # Supervise predictions before receipts. Do not reveal future queries
        # or their labels to the state update or the choice of a question.
        stream = self.read(history,received)
        fast = self.mass(stream)
        next_p = (fast[:,:-1]*history[:,1:]).sum(-1)
        old = F.binary_cross_entropy(next_p,received[:,1:].float())
        last = stream[:,-1]
        probe_p = (fast[:,-1,None]*candidates).sum(-1)
        per_probe = F.binary_cross_entropy(probe_p,answers.float(),reduction="none")
        calibration = (per_probe*taken).sum()/taken.sum().clamp_min(1)
        fact = self.branch(last,candidates,answers)
        states = torch.cat([last[:,None],fact],1)
        guesses = scores(self.mass(states),later)
        truth = labels.view(len(history),-1,2)
        desired = torch.cat([truth,~truth.any(-1,keepdim=True)],-1).float()
        cost = F.binary_cross_entropy(guesses,desired[:,None].expand_as(guesses),reduction="none").mean((2,3))
        branches = (cost[:,1:]*taken).sum()/taken.sum().clamp_min(1)
        return (old+.5*calibration+cost[:,0].mean()+branches)/3.5


def old_state(p,replies,drift=.18):
    from .discovery import Belief,Experience
    check(p)
    if p.ndim!=2 or len(p)!=16 or replies.shape!=(16,) or replies.dtype!=torch.bool:
        raise ValueError("a single observed history required")
    m = Belief(p.size(-1),drift=drift)
    for i,r in enumerate(replies):
        if i==14:
            m.uncertain()
        m.observe(Experience(i+1,p[i],bool(r)))
    return m.mass


def estimate(current,forecast,practice,reader=None,old=None):
    """Consider both outcomes, forgetting both until an actual receipt arrives."""
    check(forecast)
    check(practice)
    if (current.shape!=(7,) or forecast.ndim!=2 or len(forecast)>12 or
            practice.shape!=(256,7) or (reader is None)!=(old is None)):
        raise ValueError("bounded inquiry and fixed practice bank required")
    p,yes,no = alternatives(current,forecast)
    n = len(p)
    if reader is not None and n:
        guesses = torch.arange(2).eq(0)[:,None].expand(2,n)
        imagined = reader.branch(old.expand(2,-1,-1),forecast.expand(2,-1,-1),guesses)
        yes,no = reader.mass(imagined)
    combined = torch.cat((current[None],yes,no))
    benefit = 6.*scores(combined[None],practice[None])[0].max(-1).values.mean(1)
    net = p*benefit[1:1+n]+(1.-p)*benefit[1+n:]-benefit[0]
    info = entropy(p)-entropy(forecast)@current
    return Options(p,yes,no,net,info.clamp_min(0))


def adopt(reader,old,x,receipt):
    if x.shape!=(7,) or type(receipt) is not bool:
        raise ValueError("one real outcome for one alternative")
    result = reader.branch(old,x[None,None],torch.tensor([[receipt]]))
    return reader.mass(result)[0,0]


def select(opportunity,price=.05):
    if not 0<=price<=1. or not torch.isfinite(opportunity.value).all():
        raise ValueError("invalid cost or benefit")
    if not len(opportunity.p):
        return None
    i = int(opportunity.value.argmax())
    return i if float(opportunity.value[i])>price else None
