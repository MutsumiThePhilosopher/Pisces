"""Train the same associative world by asking when recall predicts something new.

For each real receipt, the training target compares the *past* effects with
this receipt and with repeating the current observation. Neither similarity
to the receipt nor its index is available at inference. Position removal is
an ablation of three columns in the existing ranker, shared by all actions.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch

from . import experience,recall,recall_fit as fit,world_fit


DISTANCE = (10,11,18)


def targets(rgb,size):
    """Soft responsibility proportional to improvement over the present image."""
    b,steps = rgb.shape[:2]
    if rgb.ndim!=5 or steps<2 or not 1<=size<=64 or rgb.dtype!=torch.uint8:
        raise ValueError("need a sequence of camera observations")
    # No crops, timing thresholds, button types or page indices.
    mono = rgb.float().mean(-1)/255.
    mass = mono.new_zeros(b,steps-1,size+1)
    mass[:,:,0] = 1.
    for t in range(1,steps-1):
        past = mono[:,max(1,t+1-size):t+1]
        err = (mono[:,t+1,None]-past).abs().mean((-2,-1))
        current = err[:,-1:]
        gain = ((current-err.amin(1,keepdim=True))/(current+.0005)).clamp(0,1)
        # Reject small, accidental advantages. Split equally for identical outcomes.
        weight = gain.square()
        prob = (-16*err/(current+.0005)).softmax(1)
        mass[:,t,:1] = 1-weight
        mass[:,t,-err.size(1):] = weight*prob
    return mass


def practice(net,base,archives,sources):
    x,records = fit.read_data(net,base,archives,"train")
    inputs = [q for r in records for q in r["sources"]]
    if len(inputs)!=len(sources):
        raise ValueError("provide the raw source for each archive")
    batches = []
    for path,expected in zip(sources,inputs,strict=True):
        if experience.digest(path/"summary.json")!=expected["source"]:
            raise ValueError("raw source differs from prepared history")
        for i,(rgb,_,_) in enumerate(experience.load_series(path)):
            batches.append(targets(rgb,net.limit))
            if i+1==expected["groups"]:
                break
        if i+1!=expected["groups"]:
            raise ValueError("missing history")
    y = torch.cat(batches)
    if y.shape!=x["scores"].shape or (y.masked_select(~x["scores"].isfinite())>0).any():
        raise ValueError("target points outside accessible history")
    return dict(x,target=y),records


@torch.no_grad()
def forget_position(index):
    layer = index.rank[0]
    if layer.in_features!=19:
        raise ValueError("recheck feature order")
    layer.weight[:,list(DISTANCE)] = 0.


def loss(net,x,mixture):
    logp = fit.table(net.index,x)
    safe = torch.where(torch.isneginf(logp),0.,logp)
    cross = -(safe*x["target"]).sum(-1)
    result = cross[:,1:].mean()
    if mixture:
        score = x["scores"]*net.c.evidence
        relative = score-score.amax(-1,keepdim=True)
        result = result-mixture*torch.logsumexp(relative+logp,-1)[:,1:].mean()
    return result


def train(args):
    start = time.monotonic()
    base,meta = world_fit.load(args.base)
    torch.manual_seed(args.seed)
    net = recall.World(base)
    module = net.index
    module.activity_scale.requires_grad_(False)
    module.residual.requires_grad_(False)
    if not args.distance:
        forget_position(module)
    opt = torch.optim.AdamW([p for p in module.parameters() if p.requires_grad],lr=.003)
    x,inputs = practice(net,meta["digest"],args.prepare,args.raw)
    gen = torch.Generator().manual_seed(args.seed+11)
    history = []
    for i in range(args.steps):
        indices = torch.randint(len(x["scores"]),(12,),generator=gen)
        opt.param_groups[0]["lr"] = .003*(.15+.85*math.cos(math.pi*.5*i/args.steps)**2)
        opt.zero_grad(set_to_none=True)
        value = loss(net,{k:v[indices] for k,v in x.items()},args.mixture)
        value.backward()
        if not args.distance:
            module.rank[0].weight.grad[:,list(DISTANCE)] = 0.
        torch.nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in (0,args.steps-1) or (i+1)%100==0:
            history.append((i+1,round(float(value.detach()),6)))
            print(*history[-1],file=sys.stderr,flush=True)
    info = dict(inputs=inputs,seed=args.seed,steps=args.steps,batch=12,training=experience.digest(__file__),
                helper=experience.digest(fit.__file__),objective="image prediction gain over persistence",
                distance=args.distance,mixture=args.mixture)
    record = fit.save(net,args.out,meta["digest"],info)
    loaded,_ = world_fit.load(args.out)
    report = fit.summary(net,x)
    if report!=fit.summary(loaded,x):
        raise RuntimeError("forecast changed on reload")
    return dict(weights=record,history=history,practice=report,seconds=time.monotonic()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--prepare",type=Path,nargs="+",required=True)
    p.add_argument("--raw",type=Path,nargs="+",required=True)
    p.add_argument("--steps",type=int,default=650)
    p.add_argument("--seed",type=int,default=23191)
    p.add_argument("--mixture",type=float,default=.05)
    p.add_argument("--distance",action="store_true")
    args = p.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("keep earlier evidence")
    if not 0<=args.mixture<=1. or not 1<=args.steps<=10000:
        raise ValueError("invalid training schedule")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(train(args),indent=2,allow_nan=False))
