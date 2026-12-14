"""Scaffolding and an explicit upper comparison for calendar dependencies.

The simulation supplies exact references and typed links like a structured
calendar. Labels are for training after a read or independent evaluation only.
A graph row need not precede its dependants in storage.
"""
from dataclasses import dataclass
from random import Random

import torch

from .encounters import all_questions,sample
from .event_data import pack
from .event_fit import projected
from .reasoning import Inputs,Guess,decode


# An arbitrary encoding that is deliberately confined to the simulator.
RELATIONS = (1,-2,0,2,-1)


def offset(day,relation):
    return 7 if day==7 else (day+RELATIONS[relation])%7


@dataclass
class Linked:
    inputs: Inputs
    target: torch.Tensor
    depth: torch.Tensor
    desired: torch.Tensor

    def queried(self,x):
        return x[torch.arange(len(self.desired)),self.desired]

    def selected(self,guess):
        return Guess(*(self.queried(item) for item in guess))


def arrange(z,answers,depth,seed):
    if (z.ndim!=3 or z.shape[:2]!=answers.shape or z.size(1)!=6 or not 1<=depth<=6
            or (answers<0).any() or (answers>7).any()):
        raise ValueError("expected two independent groups with six anchor judgments")
    rng = Random(seed)
    targets,relations,refs,levels,orders,picks = [],[],[],[],[],[]
    n,s,h = len(z),6+2*depth,z.size(-1)
    for row in answers.tolist():
        order = rng.sample(range(s),s)
        inverse = [order.index(i) for i in range(s)]
        parent = list(range(6))
        codes = [0]*6
        distance = [0]*6
        for lo in (0,3):
            before = lo+rng.randrange(3)
            for j in range(depth):
                parent.append(before)
                code = rng.randrange(len(RELATIONS))
                codes.append(code)
                distance.append(j+1)
                row.append(offset(row[before],code))
                before = len(row)-1
        # No answers are used when picking a question. Depth is balanced
        # for the scorer; no depth metadata reaches the recurrent model.
        level = rng.randrange(depth+1)
        selected = rng.choice([idx for idx,d in enumerate(distance) if d==level])
        picks.append(inverse[selected])
        targets.append([row[i] for i in order])
        relations.append([codes[i] for i in order])
        refs.append([inverse[parent[i]] for i in order])
        levels.append([distance[i] for i in order])
        orders.append(order)
    sorted_z = torch.cat([z,z.new_zeros(n,2*depth,h)],1)
    order = torch.tensor(orders)
    anchor = sorted_z[torch.arange(n)[:,None],order]
    states = Inputs(anchor,order<6,torch.tensor(refs),torch.tensor(relations))
    return Linked(states,torch.tensor(targets),torch.tensor(levels),torch.tensor(picks))


@torch.no_grad()
def build(model,features,split,seed,n,depth):
    if split not in ("fit","dev"):
        raise ValueError("this probe uses training and development features only")
    rng = Random(seed)
    design = []
    for j in range(n):
        scene = sample(split,rng)
        design.append((scene,all_questions(split,scene,j)))
    data = pack(design,features.index,model.c.slots)
    features = projected(model,features)
    latent = []
    for ids in torch.arange(n).split(64):
        state,q = data.subset(ids).inputs(*features,model.memory)
        latent.append(model(state,q).context)
    return arrange(torch.cat(latent),data.target,depth,seed^0x399AD)


def explicit(resolver,inputs,limit=8):
    """Execute the known shift rules on *predicted* anchor distributions.

    Compose the corresponding permutations. Unavailable truth and the task
    depth are not used even by the explicit solver.
    """
    cur = torch.arange(inputs.anchors.size(1)).expand(len(inputs.anchors),-1)
    offsets = torch.tensor(RELATIONS)[inputs.links]
    total = torch.zeros_like(cur)
    for _ in range(limit):
        done = inputs.observed.gather(1,cur)
        if done.all():
            break
        total += torch.where(done,0,offsets.gather(1,cur))
        cur = inputs.predecessors.gather(1,cur)
    if not inputs.observed.gather(1,cur).all():
        raise ValueError("cycle or excess depth")
    z = inputs.anchors.gather(1,cur[:,:,None].expand(-1,-1,inputs.anchors.size(2)))
    ids = (torch.arange(7)-total[:,:,None])%7
    all_ids = torch.cat((ids,torch.full_like(ids[:,:,:1],7)),2)
    word,pages,action = decode(resolver,z)
    belief = word.softmax(-1).amax(-1).clamp(1.e-6,1.-1.e-6).logit()
    return Guess(word.gather(-1,all_ids),pages.gather(-1,ids),action.gather(-1,all_ids),belief)
