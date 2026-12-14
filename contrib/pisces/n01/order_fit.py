"""Matched experience control. Neither step receives a hidden operation label."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn

from .backbone import file_id,resources
from .file_cell import matches,select,objective
from .file_order import KINDS
from .file_order_data import read
from .order_cell import Controller,Size,pack,restore


def analyze(result,expected,kinds):
    ok = matches(result,expected)
    if len(ok)!=2*len(kinds):
        raise ValueError("unpaired reports")
    paired = ok.view(-1,2,4).all(1)
    word = result.word.argmax(1).view(-1,2)
    action = result.action.argmax(1).view(-1,2)
    reads = result.forecast.view(-1,2,2)>0
    changes = torch.stack((word[:,0]!=word[:,1],(reads[:,0]!=reads[:,1]).any(1),
                           action[:,0]!=action[:,1]),1)
    brier = (result.forecast.sigmoid()-expected.forecast).square()
    valid = torch.tensor([k in KINDS[:3] for k in kinds])
    groups = {}
    for kind in KINDS:
        ids = torch.tensor([k==kind for k in kinds])
        groups[kind] = dict(count=int(ids.sum()),correct=paired[ids].sum(0).tolist(),
                           changed=changes[ids].sum(0).tolist())
    return dict(count=len(ok),totals=ok.sum(0).tolist(),interventions=int(valid.sum()),
                paired=paired[valid].sum(0).tolist(),by=groups,brier=float(brier.mean()),
                joint=paired[:,3].tolist())


@torch.no_grad()
def diagnose(net,x,y,kinds):
    first,second,question = x
    old = net.first(first)
    state = net.second(old,second)
    swap = torch.arange(len(state))^1
    d = net.c.hidden
    def count(z,**kwargs):
        return analyze(net.last(z,question,**kwargs),y,kinds)
    return dict(main=count(state),discard_first=count(net.second(torch.zeros_like(old),second)),
                swap_first=count(net.second(old[swap],second)),no_update=count(old[:,:d]),
                no_trace=count(net.second(old,second,recall=False)),ignore_request=count(state,read=False),
                clear=count(torch.zeros_like(state)))


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    started = time.perf_counter()
    if args.output.exists() or min(args.steps,args.batch)<1:
        raise ValueError("new target, positive budget")
    inputs,labels,_ = read(args.fit,"fit")
    x,y,kinds = read(args.dev,"dev")
    net = Controller(Size(args.model))
    trainables = list(net.parameters())
    optimizer = torch.optim.AdamW(trainables,lr=args.rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,args.steps,eta_min=args.rate*.15)
    trace = []
    generator = torch.Generator().manual_seed(args.seed+919)
    for i in range(args.steps):
        chosen = torch.randint(len(labels.word),(args.batch,),generator=generator)
        result = net(*(t[chosen] for t in inputs))
        truth = select(labels,chosen)
        error = objective(result,truth)
        optimizer.zero_grad(set_to_none=True)
        error.backward()
        norm = torch.nn.utils.clip_grad_norm_(trainables,1.,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if i==0 or (i+1)%100==0 or i+1==args.steps:
            with torch.no_grad():
                dev = analyze(net(*x),y,kinds)
                groups = [v["correct"][-1] for v in dev["by"].values()]
            trace.append(dict(step=i+1,loss=float(error.detach()),norm=float(norm),
                              train=matches(result,truth).sum(0).tolist(),dev=groups,
                              elapsed=time.perf_counter()-started))
            print(i+1,trace[-1]["train"][-1],groups,round(trace[-1]["elapsed"],2),file=sys.stderr,flush=True)
    info = dict(program=file_id(__file__),seed=args.seed,examples=len(labels.word),fit=file_id(args.fit),
                batch=args.batch,steps=args.steps,rate=args.rate,weights=sum(p.numel() for p in trainables),
                bytes_written=[4*net.carried,4*net.c.hidden],optimizer="AdamW cosine, clip 1")
    record = pack(net,args.output,info)
    fresh,_ = restore(args.output)
    return dict(checkpoint=record,learning=trace,development=diagnose(fresh,x,y,kinds),dev_file=file_id(args.dev),
                fields=["four classes","both reads","chosen action","joint"],
                elapsed=time.perf_counter()-started,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for key in ("fit","dev","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--model",choices=("bag","ordered","local"),default="ordered")
    cli.add_argument("--seed",type=int,default=90811)
    cli.add_argument("--batch",type=int,default=32)
    cli.add_argument("--steps",type=int,default=800)
    cli.add_argument("--rate",type=float,default=.002)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
