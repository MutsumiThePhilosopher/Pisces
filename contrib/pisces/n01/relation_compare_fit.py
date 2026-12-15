"""Jointly train appearance recall and command discrimination on recorded outcomes."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from . import experience,relation,relation_contrast as contrast,relation_data as data,relation_fit


def evaluate(graph,batch,coefficient=.5,retain=0.):
    y = batch["target"]
    scores = batch["scores"]
    seen = {k:v.flatten(0,1) for k,v in batch.items() if k not in ("scores","target","distinct")}
    logp = graph(seen).unflatten(0,(len(y),2))
    safe = torch.where(torch.isneginf(logp[:,0]),0.,logp[:,0])
    cross = -(safe*y).sum(1)
    forecast = torch.logsumexp(logp+scores,2)
    risk = scores[:,0].amax(1)-forecast[:,0]
    # Given one observed interaction, which command better predicted it?
    margin = forecast[:,0]-forecast[:,1]
    pair = F.softplus(-margin)
    # Retain a previously informative discrimination if the same receipt
    # still supports it. This is only a soft training objective.
    incumbent = (scores[:,0,0]-scores[:,1,0]).clamp(0,4)
    interference = (incumbent-margin).relu()*incumbent.clamp_max(1)
    weight = batch["distinct"].float()
    terms = cross+.05*risk+weight*(coefficient*pair+retain*interference)
    measure = torch.stack([cross,forecast[:,0]/16,weight*pair,weight*(margin>0),
                           weight,weight*(incumbent>0),weight*((margin<=0)&(incumbent>0))],1)
    return terms.mean(),measure.detach()


@torch.inference_mode()
def summary(graph,batch):
    rows = []
    for i in range(0,len(batch["target"]),96):
        rows.append(evaluate(graph,{k:v[i:i+96] for k,v in batch.items()})[1])
    stack = torch.cat(rows).double()
    cross,score,pair,better,n,incumbent,lost = stack.sum(0).tolist()
    return dict(cross=cross/len(stack),score=score/len(stack),contrast=pair/max(n,1),
                selected=int(better),different=int(n),incumbent=int(incumbent),lost=int(lost))


def train(args):
    start = time.monotonic()
    torch.manual_seed(args.seed)
    net,parent = data.actor(args.parent,relation.Spec())
    x,used = contrast.read(args.train,parent,"train")
    dev,control = contrast.read(args.dev,parent,"dev")
    if {i["seed"] for i in used}&{i["seed"] for i in control}:
        raise ValueError("overlapping samples")
    g = net.graph
    opt = torch.optim.AdamW(g.parameters(),lr=.0015,weight_decay=.003)
    gen = torch.Generator().manual_seed(args.seed+73)
    history = []
    for t in range(args.steps):
        indices = torch.randint(len(x["target"]),(48,),generator=gen)
        opt.param_groups[0]["lr"] = .0015*min(1,(t+1)/40)*(.1+.9*math.cos(math.pi*.5*t/args.steps)**2)
        opt.zero_grad(set_to_none=True)
        obj,_ = evaluate(g,{k:v[indices] for k,v in x.items()},args.strength,args.retain)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(g.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if t in (0,args.steps-1) or (t+1)%200==0:
            history.append([t+1,round(float(obj.detach()),6),round(time.monotonic()-start,3)])
            print(*history[-1],file=sys.stderr,flush=True)
    details = dict(seed=args.seed,steps=args.steps,batch=48,strength=args.strength,retain=args.retain,
                   source=used,objective="joint predictive discrimination",training=experience.digest(__file__),
                   pairs=experience.digest(contrast.__file__),features=data.signature())
    saved = relation_fit.save(net,args.out,parent,details)
    return dict(weights=saved,dev=summary(g,dev),training=summary(g,x),control=control,
                seconds=time.monotonic()-start,history=history)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("train",nargs="+",type=Path)
    p.add_argument("--dev",nargs="+",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1400)
    p.add_argument("--seed",type=int,default=23191)
    p.add_argument("--strength",type=float,default=.5)
    p.add_argument("--retain",type=float,default=0.)
    args = p.parse_args()
    if (not 1<=args.steps<=20000 or not 0<=args.strength<=10 or not 0<=args.retain<=10
            or args.out.exists() or args.out.is_symlink()):
        raise ValueError("invalid output or training parameters")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(train(args),indent=2,allow_nan=False))
