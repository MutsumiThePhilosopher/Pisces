"""Predict service time and choose a feasible amount of optional archive work."""
from dataclasses import dataclass
from time import monotonic_ns

import torch
from torch import nn
from torch.nn import functional as F

from .pace_data import BATCHES,signal


COST = 16.


class Timing(nn.Module):
    def __init__(self,signals=True):
        super().__init__()
        self.signals = signals
        self.register_buffer("center",torch.zeros(19))
        self.register_buffer("scale",torch.ones(19))
        self.net = nn.Sequential(nn.Linear(19 if signals else 4,32),nn.SiLU(),
                                 nn.Linear(32,24),nn.SiLU(),nn.Linear(24,3))

    @torch.no_grad()
    def normalize(self,x):
        if not self.training or x.ndim!=2 or x.size(1)!=19 or not torch.isfinite(x).all():
            raise ValueError("fit scaling only on complete training measurements")
        self.center.copy_(x.mean(0))
        self.scale.copy_(x.std(0).clamp_min(.025))

    def forward(self,x):
        x = ((x-self.center)/self.scale).clamp(-5.,5.)
        z = self.net(x if self.signals else x[:,:4])
        # Wall time includes waiting and I/O. Thread time remains a
        # distinct target even under the same deadline and task size.
        return 3.+z[:,0],.06+.8*z[:,1].sigmoid(),2.75+z[:,2]

    def loss(self,x,actual):
        location,width,cpu = self(x)
        wall,work = actual.log().unbind(1)
        error = (location-wall)/width
        return (.5*error.square()+width.log()).mean()+.4*F.smooth_l1_loss(cpu,work,beta=.15)


def probability(median,width,deadline):
    if not 0<deadline<=5000:
        raise ValueError("unknown service window")
    return torch.special.ndtr((median.new_tensor(deadline).log()-median)/width)


def pick(chance,price=COST):
    if (not 0<=price<=256 or chance.shape!=(len(BATCHES),) or
            not ((0<=chance)&(chance<=1)).all()):
        raise ValueError("invalid throughput decision")
    value = chance*chance.new_tensor(BATCHES)-price*(1.-chance)
    i = int(value.argmax())
    return BATCHES[i] if float(value[i])>0. else 0


@dataclass(frozen=True)
class Proposal:
    count: int
    overhead_ms: float
    chance: tuple = ()
    median_ms: tuple = ()
    work_ms: tuple = ()


@torch.inference_mode()
def decide(model,trace,batch,deadline,price=COST):
    """One bounded decision. No access to the load placement or future receipts."""
    start = monotonic_ns()
    if len(batch)!=max(BATCHES):
        raise ValueError("incomplete backlog")
    x = torch.tensor([signal(trace,batch[:n]) for n in BATCHES])
    location,width,cpu = model(x)
    available = max(.001,deadline-(monotonic_ns()-start)*1.e-6)
    chances = probability(location,width,available)
    selected = pick(chances,price)
    predictions = tuple(chances.tolist()),tuple(location.exp().tolist()),tuple(cpu.exp().tolist())
    return Proposal(selected,(monotonic_ns()-start)*1.e-6,*predictions)


def simple(history,cpu,deadline):
    """Estimate work from the typical batch cost and most recent slowdown."""
    start = monotonic_ns()
    last = history[-1]
    ratio = max(1.,last["ms"]/max(.001,last["cpu"]))
    choices = [n for n,t in zip(BATCHES,cpu,strict=True) if t*ratio<=deadline]
    return Proposal(max([0,*choices]),(monotonic_ns()-start)*1.e-6)
