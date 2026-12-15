"""One neural read over *completed* pairs of witnessed observations.

The visual target is the frozen multimodal representation. Movement in that
space is neither a reward nor proof of progress. The same attention predicts
conditional time, grounds recalls and supplies the next neural read.
"""
from dataclasses import asdict,dataclass
from hashlib import sha256
from pathlib import Path
import math

import torch
from torch import nn

from . import experience_outlook as base
from .conjecture import digest


FORMAT = "witnessed-transitions/1"


def implementation():
    return digest([base.source(),sha256(Path(__file__).read_bytes()).hexdigest()])


@dataclass(frozen=True)
class Link:
    before: str
    after: str
    operation: str|None
    start: int
    available: int
    # Elapsed time from the committed proposal to its report, and the device
    # interval. These are unknown for unissued, passive or unconfirmed events.
    cost: tuple|None

    def __post_init__(self):
        if (not self.before or self.before==self.after or not self.after
                or not 0<self.start<self.available
                or self.cost is not None and (not self.operation or len(self.cost)!=2
                    or not all(math.isfinite(v) and v>=0 for v in self.cost))):
            raise ValueError("invalid transition")


def elapsed(sent,arrived,report):
    begin,end = report.get("actual_start"),report.get("actual_end")
    if (report.get("status")=="confirmed" and sent and begin and end
            and sent<=begin<=end<=arrived):
        return ((arrived-sent)/1.e6,(end-begin)/1.e6)


@dataclass
class Bank:
    links: tuple[Link,...]
    x: torch.Tensor
    before: torch.Tensor
    after: torch.Tensor
    arrived: torch.Tensor
    started: torch.Tensor
    cost: torch.Tensor
    timed: torch.Tensor

    @classmethod
    def gather(cls,memory,links,x):
        loc = {ref:i for i,ref in enumerate(memory.ids)}
        if (not links or len(x)!=len(links) or len({r.after for r in links})!=len(links)
                or x.shape[1:]!=memory.queries.shape[1:]):
            raise ValueError("unbound transition bank")
        p = [loc[r.before] for r in links]
        q = [loc[r.after] for r in links]
        # Semantics may have been measured *after* freezing the question but
        # must have actually arrived by the time its answer becomes available.
        arrived = torch.tensor([r.available for r in links],dtype=torch.long)
        start = torch.tensor([r.start for r in links],dtype=torch.long)
        if ((memory.arrived[p]>arrived).any() or not torch.equal(memory.arrived[q],arrived)
                or (arrived[1:]<arrived[:-1]).any() or not x.isfinite().all()):
            raise ValueError("outcome chronology changed")
        cost = torch.tensor([r.cost or (0.,0.) for r in links],dtype=torch.float32)
        return cls(tuple(links),x,memory.values[p].float(),memory.values[q].float(),
                   arrived,start,cost,torch.tensor([r.cost is not None for r in links]))

    def subset(self,ids):
        return Bank(tuple(self.links[i] for i in ids),
                    *(getattr(self,k)[ids] for k in ("x","before","after","arrived","started","cost","timed")))

    def appended(self,memory,link,x):
        update = Bank.gather(memory,[link],x[None])
        if link.available<self.arrived[-1] or any(r.after==link.after for r in self.links):
            raise ValueError("outcome repeated or late")
        return Bank((*self.links,link),
                    *(torch.cat((getattr(self,k),getattr(update,k))) for k in
                      ("x","before","after","arrived","started","cost","timed")))

    def identity(self):
        return digest([[asdict(r) for r in self.links],
                       *[base.embedding_id(z) for z in (self.x,self.before,self.after)]])


@dataclass
class Read:
    value: torch.Tensor
    attention: torch.Tensor
    scores: torch.Tensor
    time: torch.Tensor
    timed: torch.Tensor
    change: torch.Tensor
    dispersion: torch.Tensor


def distance(u,v):
    return torch.cdist(u,v,compute_mode="donot_use_mm_for_euclid_dist")


def norm_distance(u,v):
    # Avoid a quadratic temporary in the hidden dimension.
    return (u.square().sum(1)[:,None]+v.square().sum(1)[None,:]-2*u@v.T).clamp_min(0).sqrt()


def masked(score,mask):
    # Empty support means no read, including for a missing time label.
    keep = mask.any(-1,keepdim=True)
    weights = score.masked_fill(~mask,-torch.inf)
    return torch.where(keep,weights,0.).softmax(-1)*mask


class Transition(nn.Module):
    """Learn when to reuse an outcome, transfer its change or keep the prior.

    All quantities at the right of the attention mask are predictions only.
    The cost head is conditional on a timed, confirmed return. It cannot
    price refusal, infer a goal, or turn a failure into a zero-second action.
    """
    def __init__(self,width):
        super().__init__()
        self.width = width
        self.groups = (width,width,width,base.es.ACTION,base.VISION_WIDTH,2)
        n = len(self.groups)+5
        self.read = nn.Sequential(nn.Linear(n,width//2),nn.SiLU(),nn.Linear(width//2,4))
        self.register_buffer("spread",torch.ones(n))
        self.register_buffer("variance",torch.tensor(1.))
        self.register_buffer("duration_scale",torch.ones(2))

    def features(self,x,current,at,memory,*,exclude=None):
        # Prior state, intended action, AV01, actual content and previous
        # consequences. No future observation, label, action ID or score.
        if (x.shape!=(len(at),sum(self.groups)) or current.shape!=(len(at),2560)
                or not x.isfinite().all() or not current.isfinite().all()):
            raise ValueError("invalid transition query")
        active = x[:,3*self.width].bool()
        previous = memory.x[:,3*self.width].bool()
        lag = ((at[:,None]-memory.arrived).double()/1.e6)
        allowed = lag>0
        if exclude is not None:
            allowed &= ~exclude.bool()[None,:]
        terms = [distance(p,q) for p,q in zip(x.split(self.groups,1),
                                              memory.x.split(self.groups,1),strict=True)]
        terms += [norm_distance(current,memory.before),norm_distance(current,memory.after),
                  lag.float().clamp_min(0),previous.float()[None,:].expand_as(lag),
                  active.float()[:,None].expand_as(lag)]
        return torch.stack(terms,-1),allowed

    @torch.no_grad()
    def scale(self,train,features):
        delta,allowed = features
        valid = delta.masked_fill(~allowed[:,:,None]|(delta==0),torch.inf).amin(1)
        for out,col in zip(self.spread,valid.T):
            if col.isfinite().any():
                out.copy_(col[col.isfinite()].median().clamp_min(1.e-5))
        self.variance.copy_((train.after-train.after.mean(0)).square().sum(-1).mean().clamp_min(1.e-6))
        if train.timed.any():
            self.duration_scale.copy_(train.cost[train.timed].log1p().std(0,unbiased=False).clamp_min(.01))

    def forward(self,features,prior,memory):
        delta,allowed = features
        logits = self.read(torch.log1p(delta/self.spread))
        score = logits[:,:,0]
        weights = masked(score,allowed)
        direct,residual,_ = (weights[:,:,None]*logits[:,:,1:].softmax(-1)).unbind(-1)
        change = memory.after-memory.before
        value = prior*(1-direct.sum(-1,keepdim=True))+direct@memory.after+residual@change
        # An unknown duration never participates in the cost estimate.
        timed = masked(score,allowed & memory.timed[None,:] & delta[:,:,-1].bool())
        cost = (timed@memory.cost.log1p()).expm1()
        variation = (weights@change.square().sum(1))/self.variance
        spread = ((weights@memory.after.square().sum(1))
                  -(weights@memory.after).square().sum(1)).clamp_min(0)/self.variance
        return Read(value,weights,score,cost,timed,variation,spread)

    def objective(self,pred,observations,valid):
        loss = (pred.value-observations.after).square().sum(1)/self.variance
        seen = observations.timed & pred.timed.any(1) & valid
        if not valid.any():
            raise ValueError("no earlier outcomes")
        if seen.any():
            cost = (pred.time[seen].log1p()-observations.cost[seen].log1p())/self.duration_scale
            return loss[valid].mean()+.05*nn.functional.smooth_l1_loss(cost,torch.zeros_like(cost))
        return loss[valid].mean()
