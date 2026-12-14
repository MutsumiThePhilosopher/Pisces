"""Interleaved corrections, retained requests and questions about other views.

Only this training and scoring side sees which observation was decisive.
Keys, styles and target positions are never in a deployed memory.
"""
from dataclasses import dataclass
from random import Random

import torch

from . import encounters


@dataclass(frozen=True)
class Exchange:
    messages: tuple
    queries: tuple
    positions: tuple
    targets: tuple
    changed: int
    final_relevant: bool

    def visible(self):
        return tuple((m.visible,m.dt) for m in self.messages),tuple(q.text for q in self.queries)


def locate(messages,q):
    available = [i for i,item in enumerate(messages)
                 if q.group==item.group and (q.role==2)==(item.role==2)]
    if not available:
        raise ValueError("missing earlier observation")
    return available[0] if q.role==0 else available[-1]


def dialogues(split,seed,count, *, curriculum=False, fresh=False):
    if split not in ("fit","dev","test") or not 1<=count<=100000:
        raise ValueError("unknown split or length")
    if curriculum and split!="fit":
        raise ValueError("additional lessons are training only")
    if curriculum:
        from .lessons import curriculum as practice
        more = practice()
    rng = Random(seed)
    for step in range(count):
        history = encounters.sample(split,rng)
        groups = history.group_ids
        group = rng.choice(groups)
        # Keep all meaningful observations rather than losing the oldest
        # one to the eight-row limit. The extra receipt can be followed by
        # an irrelevant one, or by a notification from a different person.
        base = [x for x in history.messages if x.group>=0]
        side = [x for x in history.messages if x.group<0]
        rows = list(history.messages)
        changed = -1
        if fresh or step%4!=3:
            sample = [x for x in base if x.group==group and x.role!=2]
            last = sample[-1].day
            day = 7 if step%4==0 else rng.choice([j for j in range(7) if j!=last])
            if day==7 and last==7:
                day = rng.randrange(7)
            revised = encounters.message(split,group,1,day,rng.randrange(len(encounters.OFFICIAL[split])),
                                         rng.choice([0,1,4,20,rng.randrange(1,4000)]))
            rows = base+[revised]
            changed = group
            # A revision need not coincide with the last notification.
            coin = rng.randrange(4)
            if coin<2:
                rows.insert(rng.randint(0,len(base)),side[0])
            elif coin==2:
                rows.append(side[0])
            else:
                other, = [g for g in groups if g!=group]
                role = rng.choice([1,2])
                rows.append(encounters.message(split,other,role,rng.randrange(7),
                                              rng.randrange(len(encounters.OFFICIAL[split])),rng.randrange(90)))
        queries = []
        for identity in groups:
            for role,choices in enumerate(encounters.QUERIES[split]):
                if curriculum and rng.random()<.70:
                    query = rng.choice(more[identity,role])
                else:
                    query = encounters.request(split,identity,role,rng.randrange(len(choices)))
                queries.append(query)
        at = tuple(locate(rows,q) for q in queries)
        key = next((i for i,q in enumerate(queries) if q.group==changed and q.role==1),-1)
        yield Exchange(tuple(rows),tuple(queries),at,tuple(rows[i].day for i in at),
                       key,key>=0 and at[key]==len(rows)-1)


@dataclass(frozen=True)
class Dataset:
    events: torch.Tensor
    queries: torch.Tensor
    offsets: torch.Tensor
    target: torch.Tensor
    location: torch.Tensor
    edited: torch.Tensor
    latest: torch.Tensor

    def batch(self,table,rows,decoder):
        state = decoder.memory.packed(table[self.events[rows]],self.offsets[rows],self.events[rows]>=0)
        return state,table[self.queries[rows]]


def collect(rows,agent):
    docs = list(rows)
    if not docs or not all(1<=len(row.messages)<=agent.mem.c.slots for row in docs):
        raise ValueError("bounded material required")
    # The anonymous encoder sees only distinct texts in sorted order,
    # separately for stored observations and subsequent questions.
    bank = []
    book = {}
    for kind in [False,True]:
        texts = sorted(set(t for d in docs for t in ([q.text for q in d.queries] if kind else
                                                      [m.visible for m in d.messages])))
        for i in range(0,len(texts),96):
            lines = texts[i:i+96]
            z = agent.vector(lines,question=kind)
            for x,v in zip(lines,z,strict=True):
                book[kind,x] = len(bank)
                bank.append(v)
    table = torch.stack(bank)
    k = agent.mem.c.slots
    idx,ask,seconds,answers,evidence,edited,latest = [],[],[],[],[],[],[]
    for item in docs:
        pad = k-len(item.messages)
        idx.append([-1]*pad+[book[False,m.visible] for m in item.messages])
        ask.append([book[True,q.text] for q in item.queries])
        seconds.append([0]*pad+[m.dt for m in item.messages])
        answers.append(item.targets)
        evidence.append([i+pad for i in item.positions])
        edited.append(item.changed)
        latest.append(item.final_relevant)
    return Dataset(*(torch.tensor(x) for x in (idx,ask,seconds,answers,evidence,edited,latest))),table
