"""Online, bounded trust corrections from the actual consequences of adopted changes.

A visible empty page is evidence against the proposed replacement. It
doesn't reveal the original correct day. A deferral has no page and can't
supply this signal. Neither unavailable outcomes nor unchosen tools enter
the update. Matrix and intercept-only models share the same update rule.
"""
from dataclasses import dataclass
import math

import numpy as np

from .plastic import Matrix
from .service import Status


@dataclass(frozen=True)
class Disclosure:
    status: Status
    switched: bool
    opened: bool
    rows: int | None

    def __post_init__(self):
        if (self.switched and self.status!=Status.RETURNED or self.opened!=(self.rows is not None)
                or self.rows is not None and self.rows not in (0,1)):
            raise ValueError("invalid observed receipt")

    def replacement_evidence(self):
        return self.rows if self.switched and self.opened else None


@dataclass(frozen=True)
class Estimate:
    probability: np.ndarray       # tool returned and proposed a switch
    initial: np.ndarray           # P(replacement right | proposed a switch)
    either: np.ndarray            # P(original or replacement right | switch)
    bonus: np.ndarray
    fees: np.ndarray
    allowed: np.ndarray


@dataclass(frozen=True)
class Ticket:
    route: int
    adopt: bool
    base: float
    estimated: float
    key: np.ndarray
    net: np.ndarray


def estimates(belief,intent,allowed,cost):
    p = belief.prior.detach().cpu().numpy()[:,None]
    q0,q1,good = np.moveaxis(belief.conditional.detach().cpu().numpy(),-1,0)
    changed = (1-p)*q0+p*q1
    new = (1-p)*q0*good/np.maximum(changed,1.e-12)
    old = (p*q1)/np.maximum(changed,1.e-12)
    offered = belief.status[:,:,Status.RETURNED].detach().cpu().numpy()
    return Estimate(offered*changed,new,(new+old).clip(0.,1.),
                    cost.epistemic*intent.information.detach().cpu().numpy(),
                    intent.expense.detach().cpu().numpy(),allowed.detach().cpu().numpy())


def normalized(key):
    v = np.asarray(key,dtype=np.float32)
    if not np.isfinite(v).all() or not v.ndim==1 or np.linalg.norm(v)==0:
        raise ValueError("missing query key")
    return v/np.linalg.norm(v)


def context_key(latent,age,mode):
    if mode=="scalar":
        return np.ones(1,dtype=np.float32)
    # Separate multiple contexts with the same frozen query representation
    # used in memory addressing. Avoid labels and hand-authored role codes.
    if not 0<=age<=2:
        raise ValueError("unexpected time input")
    z = normalized(latent)
    return normalized(np.r_[.40,z,(age-.5)*1.5,(age-.5)*z])


class Feedback:
    def __init__(self,width,mode="matrix",gate=.22,half_life=5400.):
        if mode not in ("matrix","scalar","frozen","other_tool","lagged"):
            raise ValueError("unknown mode")
        if not 0<=gate<=1 or not 0<half_life<math.inf:
            raise ValueError("invalid update")
        self.mode = mode
        self.gate = gate
        self.half_life = half_life
        self.width = 1 if mode=="scalar" else 2+width*2
        self.memory = Matrix(1,2*self.width,1)
        self.pending = None
        self.updates = 0
        self.last_issue = None

    def age(self,seconds):
        self.memory.advance(seconds,self.half_life)

    def key(self,latent,age,slot):
        key = context_key(latent,age,self.mode)
        if len(key)!=self.width or slot not in (0,1):
            raise ValueError("wrong size or tool")
        k = np.zeros((1,self.width*2),dtype=np.float32)
        k[0,slot*self.width:(slot+1)*self.width] = key
        return k

    def propose(self,stats,index,latent,age):
        if self.last_issue is not None:
            raise ValueError("unsettled decision")
        keys = [self.key(latent,age,j) for j in (0,1)]
        predicted = np.array([self.memory.read(k).item() for k in keys])
        # Preserve the model's probability that neither competing day is
        # correct. A residual revises only their relative plausibility.
        updated = np.clip(stats.initial[index]+predicted,0.,stats.either[index])
        advantage = (2*updated-stats.either[index])*stats.probability[index]
        net = np.maximum(0.,advantage)+stats.bonus[index]-stats.fees[index]
        allowed = stats.allowed[index]
        route = int(np.argmax(np.r_[0.,np.where(allowed,net,-np.inf)]))
        idx = max(0,route-1)
        ticket = Ticket(route,bool(route and advantage[idx]>0),float(stats.initial[index,idx]),
                        float(updated[idx]),keys[idx],net)
        self.last_issue = ticket
        return ticket

    def settle(self,ticket,receipt):
        if ticket is not self.last_issue or not isinstance(ticket,Ticket):
            raise ValueError("reply does not belong to the active decision")
        if (ticket.route==0 and receipt.status!=Status.NOT_STARTED or
                receipt.switched and not (ticket.route and ticket.adopt)):
            raise ValueError("outcome does not match issued action")
        self.last_issue = None
        observation = receipt.replacement_evidence()
        if observation is None or self.mode=="frozen":
            return
        residual = observation-ticket.base
        if self.mode=="lagged":
            # Use a previous public result as a deliberately misaligned control.
            old,self.pending = self.pending,residual
            if old is None:
                return
            residual = old
        k = ticket.key
        if self.mode=="other_tool":
            k = np.roll(k,self.width,axis=1)
        self.memory.feedback(k,np.array([[residual]]),self.gate)
        self.updates += 1
