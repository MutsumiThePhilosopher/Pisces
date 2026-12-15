"""Episodic attention over resolved, comparable transitions of this trajectory.

The reference pool advances at receipt time, independent of who generated
the current answer. It never contains the observation being predicted.
"""
from collections import deque
from dataclasses import asdict
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import activities as a,experience_state as es


RETAIN = 96
WIDTH = es.EVIDENCE+2
REVISION = "outcome-attention/1"


class Resolved:
    """Causal sufficient context. Uses the same eligibility as background pairing."""
    def __init__(self):
        self.pairs = deque(maxlen=RETAIN)
        self.last = None
        self.interrupted = False

    def enter(self,event,evidence):
        if event.role==a.ACTOR:
            self.interrupted = True
        elif event.role==es.SCENE:
            current = event.frame
            if self.last is not None:
                old,at,v = self.last
                if (not self.interrupted and current.match(old)
                        and 8.<=current.time-at/1.e6<=12.):
                    self.pairs.append(torch.cat((v,v.new_tensor([current.compare(old),1.]))))
            self.last = current,event.at,evidence
            self.interrupted = event.pending

    def packed(self):
        tail = torch.stack(list(reversed(self.pairs))) if self.pairs else torch.empty((0,WIDTH))
        return F.pad(tail,(0,0,0,RETAIN-len(tail)))

    def snapshot(self):
        return dict(memory=self.packed(),last=(self.last[2] if self.last else torch.zeros(es.EVIDENCE)))

    def description(self):
        return dict(sight=asdict(self.last[0]) if self.last else None,
                    at=self.last[1] if self.last else None,interrupted=self.interrupted)

    def load(self,description,blocks):
        self.pairs.extend(v for v in reversed(blocks["memory"]) if v[-1])
        self.interrupted = description["interrupted"]
        if description["sight"]:
            self.last = es.Sight(**description["sight"]),description["at"],blocks["last"]

    def encode(self,events,batch):
        history = []
        current = None
        for event,v in zip(events,batch.evidence,strict=True):
            self.enter(event,v)
            if current is None or event.role==es.SCENE:
                current = self.packed().flatten()
            history.append(current)
        return batch._replace(evidence=torch.cat((batch.evidence,torch.stack(history)),-1))


class Posterior(NamedTuple):
    observed: torch.Tensor
    latent: torch.Tensor
    memory: torch.Tensor
    reference: torch.Tensor
    response: torch.Tensor

    def bank(self):
        return es.Posterior(*self[:4]).bank()

    def last(self):
        return self.take(slice(-1,None))

    def take(self,idx):
        return Posterior(*(v[idx] for v in self))


class Associative(es.Resident):
    """Reuse the encoder and semantic adapter; learn a local transition metric."""
    def __init__(self,c):
        super().__init__(c)
        self.metric = nn.Linear(es.EVIDENCE,c.width,bias=False)
        self.precision = nn.Parameter(torch.tensor(1.))
        self.recency = nn.Parameter(torch.tensor(-1.))
        self.context = nn.Linear(3,c.width,bias=False)
        self.blend = nn.Parameter(torch.tensor(0.))
        self.episodic_version = REVISION

    def contextualise(self,events,x):
        return Resolved().encode(events,x)

    def recall(self,current,prior):
        z = torch.cat((current[:,None],prior[:,:,:-2]),1)
        scaled = ((z-self.average)*self.inverse).clamp(-3.,3.)
        representation = self.metric(scaled)
        dist = (representation[:,1:]-representation[:,:1]).square().mean(-1)
        ages = torch.arange(RETAIN,device=z.device).float()/RETAIN
        raw = -dist*self.precision.clamp(-2.,5.).exp()-ages*F.softplus(self.recency)
        valid = prior[:,:,-1]
        affinity = raw.masked_fill(~valid.bool(),-1.e8).softmax(1)*valid
        matches = (affinity*prior[:,:,-2]).sum(1)
        confidence = affinity.square().sum(1)
        support = valid.mean(1)
        return torch.stack((matches,confidence,support),-1)

    def advance(self,x,start=None,*,write_mask=None):
        current,pool = x.evidence.split((es.EVIDENCE,WIDTH*RETAIN),dim=1)
        response = self.recall(current,pool.reshape(-1,RETAIN,WIDTH))
        state = super().advance(x._replace(evidence=current),start,write_mask=write_mask)
        signal = self.context(response)
        # The result is visible to normal generation, not just the loss.
        visible = state.observed+signal[:,None]
        return Posterior(visible,state.latent,state.memory,state.reference,response)

    def predict(self,state,action):
        original = super().predict(state,action)
        rate,concentration,support = state.response.unbind(-1)
        # Sparse evidence is uncertain. Learn how much to borrow; do not
        # attach passively observed outcomes to an untried tool.
        weight = self.blend.sigmoid()*(1-action[:,0])*support
        estimate = torch.lerp(original[:,0].sigmoid(),rate,weight)
        return torch.cat((torch.logit(estimate,eps=1.e-6)[:,None],original[:,1:]),1)
