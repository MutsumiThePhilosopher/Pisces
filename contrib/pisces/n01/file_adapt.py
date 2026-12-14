"""Optimize an earlier semantic WRITE directly against later physical observations.

Every sample is a fresh training episode. The controller and foundation
model are fixed. Only the interface that sees the middle receipt is updated.
The first turn participates in the gradient path, but has no model update.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from random import Random
import sys
import time

import torch
from torch.nn import functional as F

from . import file_cell,file_echo,file_cues,file_practice,native
from .backbone import file_id,load,reset,resources
from .bridge import Passage
from .file_echo_fit import validate
from .file_grains import Glyphs


class Course:
    def __init__(self,path,fit,seed):
        self.rows,ids,cfg = file_cues.read(fit,"fit")
        if cfg["encoder"]!=Glyphs().info:
            raise ValueError("incompatible first and third turn")
        _,self.index,self.labels = file_practice.observations(path,ids,cfg)
        self.texts = tuple(ids)
        self.by_event = defaultdict(list)
        for i,j in enumerate(self.index[1].tolist()):
            self.by_event[j].append(i)
        self.rng = Random(seed)
        self.queue = []

    def next(self,batch):
        if not self.queue:
            self.queue = list(self.by_event)
            self.rng.shuffle(self.queue)
        b = self.queue.pop()
        ids = self.rng.sample(self.by_event[b],batch)
        a,_,q = self.index[:,ids]
        return self.rows[a],[self.texts[b]]*len(ids),self.rows[q],file_cell.select(self.labels,ids)


def trainable(net):
    net.requires_grad_(False)
    net.survey.write.requires_grad_(True)
    net.survey.initial.requires_grad_(True)
    net.expand.requires_grad_(True)
    net.reduce.requires_grad_(True)
    return [p for p in net.parameters() if p.requires_grad]


def compute(actor,net,pipe,one,lines,late,labels,*,audit=False):
    one = one.detach().requires_grad_(True)
    old = actor.first(one)
    old.retain_grad()
    write = net.capture(pipe,old,lines)
    write.retain_grad()
    next_state = net.reduce(net.normalize(write))
    # Only now does the later preference arrive. No target has been read.
    submitted = actor.choose(next_state,late)
    if audit:
        detached = net(pipe,torch.zeros_like(old),lines)
        if torch.autograd.grad(detached.sum(),old,allow_unused=True)[0] is not None:
            raise ValueError("broken READ still connected")
    value = file_cell.objective(submitted,labels)
    return value,submitted,one,old,write


def run(args):
    begin = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.folder.mkdir(mode=0o700,exist_ok=False)
    sensor = Glyphs()
    teacher,_ = file_cell.restore(args.controller,sensor.info)
    course = Course(args.course,args.fit,args.seed)
    processor,model,base = load(args.model,threads=args.threads)
    pipe = Passage(model,processor.tokenizer)
    net,recipe = file_echo.restore(args.initial,base["revision"],args.controller)
    if args.reinitialize:
        net.reduce.reset_parameters()
    native.checkpoint(model,pipe)
    params = trainable(net)
    optim = torch.optim.AdamW([
        {"params":net.reduce.parameters(),"lr":args.rate},
        {"params":net.expand.parameters(),"lr":args.rate*.2},
        {"params":[net.survey.initial,net.survey.write],"lr":pipe.scale*args.rate*6.}
    ],weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim,args.steps)
    recipe = dict(source=file_id(__file__),start=file_id(args.initial),reinitialize=args.reinitialize,
                  controller=file_id(args.controller),course=file_id(args.course),bank=file_id(args.fit),
                  batch=args.batch,steps=args.steps,seed=args.seed,rate=args.rate,
                  updated=sum(v.numel() for v in params),
                  scope="First turn receives gradient but its weights are frozen. No raw old input to LM.",
                  supervision="full class cross entropy, independent open likelihoods, late action cross entropy",
                  optimizer="AdamW cosine",frozen_gradients=0)
    track,snapshots = [],[]
    for i in range(args.steps):
        reset(model)
        optim.zero_grad(set_to_none=True)
        sample = course.next(args.batch)
        error,submitted,one,old,write = compute(teacher,net,pipe,*sample,audit=i==0)
        error.backward()
        if any(p.grad is not None for module in (teacher,model) for p in module.parameters()):
            raise ValueError("gradient to fixed parameter")
        rms = lambda v:float(v.grad.detach().float().square().mean().sqrt())
        gradients = [rms(v) for v in (one,old,write,net.expand.weight,net.survey.write)]
        if i==0 and not all(val>0 for val in gradients):
            raise ValueError("gradient break")
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optim.step()
        scheduler.step()
        correct = file_cell.matches(submitted,sample[-1]).sum(0).tolist()
        track.append(dict(step=i+1,counts=correct,loss=float(error.detach()),rms=gradients,
                          norm=float(norm),elapsed=time.perf_counter()-begin))
        if i<2 or (i+1)%6==0:
            print(i+1,correct,round(track[-1]["loss"],4),round(track[-1]["elapsed"],2),
                  file=sys.stderr,flush=True)
        if (i+1)%args.interval==0 or i+1==args.steps:
            dest = args.folder/f"step-{i+1:04d}.safetensors"
            saved = file_echo.preserve(net,dest,base["revision"],args.controller,dict(recipe,finished=i+1))
            snapshots.append(saved["digest"])
    model.eval()
    model.gradient_checkpointing_disable()
    reset(model)
    fresh,_ = file_echo.restore(dest,base["revision"],args.controller)
    dev = validate(fresh,pipe,teacher,sensor,args.batch*2)
    return dict(base=base,protocol=recipe,checkpoints=snapshots,
                gradient_rms=["first observation","earlier latent","WRITE output","READ map","WRITE probe"],
                training=track,development=dev,elapsed=time.perf_counter()-begin,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for k in ("model","controller","initial","fit","course","folder"):
        cli.add_argument(k,type=Path)
    cli.add_argument("--batch",type=int,default=4)
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--steps",type=int,default=96)
    cli.add_argument("--interval",type=int,default=24)
    cli.add_argument("--seed",type=int,default=77051)
    cli.add_argument("--rate",type=float,default=.003)
    cli.add_argument("--reinitialize",action="store_true")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
