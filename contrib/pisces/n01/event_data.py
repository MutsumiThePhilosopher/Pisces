"""Generate independent offline experiences. Only projected text and clocks go to Resolver."""
from random import Random
from typing import NamedTuple

import torch

from .encounters import ACTIONS,QUERIES,all_questions,cases,request,sample


class Batch(NamedTuple):
    index: torch.Tensor
    dt: torch.Tensor
    question: torch.Tensor
    target: torch.Tensor
    source: torch.Tensor
    pages: torch.Tensor

    def subset(self,ids):
        return Batch(*(x[ids] for x in self))

    def inputs(self,notice,query,memory):
        valid = self.index>=0
        return memory.packed(notice[self.index.clamp_min(0)],self.dt,valid),query[self.question]


def training(seed,n):
    rng = Random(seed)
    for _ in range(n):
        history = sample("fit",rng)
        questions = [request("fit",g,r,rng.randrange(len(QUERIES["fit"][r])))
                     for g in history.group_ids for r in range(3)]
        # Query positions and temporal slots do not share an order.
        rng.shuffle(questions)
        yield history,questions


def evaluation(split,seed,n):
    for i,(left,right,target) in enumerate(cases(split,seed,n)):
        query = list(all_questions(split,left,i))
        focus = next(k for k,q in enumerate(query) if (q.group,q.role)==(target.group,target.role))
        query[focus] = target
        yield left,query
        yield right,query


def pack(design,vocab,capacity):
    batches = []
    for history,questions in design:
        visible = history.observed()
        pad = capacity-len(visible)
        if pad<0:
            raise ValueError("would discard a supervised notice")
        observed = [-1]*pad+[vocab[text] for text,_ in visible]
        dt = [0]*pad+[delay for _,delay in visible]
        ids = [vocab[q.text] for q in questions]
        source,target,pages = [],[],[]
        for q in questions:
            slot,row = history.evidence(q)
            source.append(slot+pad)
            target.append(row.day)
            pages.append([history.execute(q,a)["rows"] for a in ACTIONS[:-1]])
        batches.append((observed,dt,ids,target,source,pages))
    return Batch(*(torch.tensor(x,dtype=torch.long) for x in zip(*batches)))
