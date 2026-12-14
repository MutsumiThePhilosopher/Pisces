"""Collect actually visited synthetic episodes and evaluate new retrospective cues.

One archive holds three different subjects. Each panel receives one relevant
cue and one without an associated *action*. A subject merely seen while
attending to a different one need not be personally investigated.
"""
from collections import defaultdict
from dataclasses import dataclass
from random import Random

import torch

from .chronicle import Traces,capture
from .continuity import Life,Mark
from .encounters import IDENTITIES,request
from .idle_scene import generate
from .initiative import choose


@dataclass
class Source:
    trace: Traces
    subject: int
    prior: int
    after: int
    outcome: int


@dataclass
class Panels:
    episodes: Traces
    cues: torch.Tensor
    correct: torch.Tensor
    old_choice: torch.Tensor
    new_choice: torch.Tensor
    truth: torch.Tensor


@torch.no_grad()
def visit(world,policy,split,seed,count,contract):
    cases = list(generate(split,seed,count,"conflict"))
    state,view = world.arrive(cases)
    slots = choose(policy(view).estimate(),view.permitted,.15)
    changed,novel = world.release(cases,state,slots)
    before = world.test(cases,state)
    after = world.test(cases,changed)
    bank = []
    for i,(case,slot) in enumerate(zip(cases,slots.tolist(),strict=True)):
        if slot==-1 or not novel[i] or case.audit(slot)=="noise":
            continue
        life = Life(world.memory,contract)
        for j,((visible,dt),enabled) in enumerate(zip(case.shown(),case.allowed,strict=True)):
            life.observe(Mark(1+case.access[j],"observation",enabled),world.obs[world.index[visible]],dt)
        if not torch.equal(state[i],life.state[0]):
            raise ValueError("live and batched histories differ")
        decision = life.propose(slot,5.)
        marker,returned = case.reveal(slot)
        trace = capture(life,decision,Mark(marker+1,"receipt",False),world.obs[world.index[returned]])
        if trace is None or not torch.equal(changed[i],life.state[0]):
            raise ValueError("mismatched live receipt")
        # These labels belong only to the teacher and independent evaluation.
        group = case.scene.messages[marker].group
        position = case.scene.group_ids.index(group)*3+1
        bank.append(Source(trace,group,int(before.action[i,position]),int(after.action[i,position]),
                           case.scene.messages[marker].day))
    return bank


def panel(world,bank,split,n,seed,reuse,alternate_cues=None):
    if alternate_cues is not None and split!="fit":
        raise ValueError("alternate lessons are for the training panel only")
    rng = Random(seed)
    language = Random(seed+4187)
    entries = defaultdict(list)
    for j,event in enumerate(bank):
        entries[event.subject].append(j)
    for ids in entries.values():
        rng.shuffle(ids)
    selections,cues,target,previous,current,truth = [],[],[],[],[],[]
    identities = set(range(len(IDENTITIES[split])))
    for _ in range(n):
        options = [k for k,v in entries.items() if v]
        if len(options)<3:
            raise ValueError("not enough different investigated subjects")
        if reuse:
            groups = rng.sample(options,3)
        else:
            # Drain long queues first. Never use a dev episode twice.
            rng.shuffle(options)
            groups = sorted(options,key=lambda g:len(entries[g]),reverse=True)[:3]
            rng.shuffle(groups)
        ids = [rng.choice(entries[g]) if reuse else entries[g].pop() for g in groups]
        selected = rng.randrange(3)
        unrelated = rng.choice(sorted(identities-set(groups)))
        entry = bank[ids[selected]]
        for g,correct in ((entry.subject,selected),(unrelated,3)):
            prompt = request(split,g,1,0)
            if alternate_cues is not None:
                prompt = language.choice([prompt,request("fit",g,1,1),*alternate_cues[g,1]])
            selections.append(ids)
            cues.append(world.index[prompt.text])
            target.append(correct)
            previous.append(entry.prior if correct<3 else -1)
            current.append(entry.after if correct<3 else -1)
            truth.append(entry.outcome if correct<3 else -1)
    memory = Traces(*(torch.cat(part) for part in zip(*(entry.trace for entry in bank))))
    addresses = torch.tensor(selections)
    if not reuse and len(addresses[::2].unique())!=n*3:
        raise ValueError("overlap between held panels")
    return Panels(memory.pick(addresses),world.queries[cues],torch.tensor(target),torch.tensor(previous),
                  torch.tensor(current),torch.tensor(truth))
