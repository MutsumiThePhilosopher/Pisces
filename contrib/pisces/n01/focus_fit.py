"""Train a common visual address without software-specific crops or location labels."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from . import experience,focus,recall,relation,relation_contrast as contrast,world_fit


def regions(rgb,motors,pairs,size):
    """Before-contact views for both proposals and all eligible prior actions."""
    batch,t = motors.shape[:2]
    if (pairs.shape!=((t-1)*batch,2,7) or
            not torch.equal(pairs[:,0],motors[:,1:].transpose(0,1).flatten(0,1))):
        raise ValueError("unordered actions")
    # The final observation supplies nothing to the addressing network.
    views = recall.expose(rgb[:,:-1].flatten(0,1))
    at = recall.keyhole(views,motors.flatten(0,1)).unflatten(0,(batch,t)).transpose(0,1)
    field = views.unflatten(0,(batch,t))[:,1:].transpose(0,1).flatten(0,1)
    rival = recall.keyhole(field,pairs[:,1])
    offsets = torch.arange(1,t)[:,None]-torch.arange(size,0,-1)[None]
    historical = at[offsets.clamp_min(0)].transpose(1,2).flatten(0,1)
    active = torch.stack([at[1:].flatten(0,1),rival],1)
    return torch.cat([active,historical],1)


def practice(paths,raw,parent,limit):
    x,records = contrast.read(paths,parent,"train")
    patches = []
    offset = 0
    for item,path in zip(records,raw,strict=True):
        if item["source"]!=experience.digest(path/"summary.json"):
            raise ValueError("wrong camera history")
        for i,(rgb,motor,_) in enumerate(experience.load_series(path)):
            end = offset+len(motor)*(motor.size(1)-1)
            patches.append(regions(rgb,motor,x["action"][offset:end],limit))
            offset = end
            if i+1==item["groups"]:
                break
    if offset!=len(x["scores"]):
        raise ValueError("truncated history")
    subset = {k:x[k] for k in ("action","past","present","scores","target","distinct")}
    subset["pixels"] = torch.cat(patches)
    return subset,records


def estimate(index,pixels,action,past,present):
    b,_,n,_ = past.shape
    key = index.encode(pixels.flatten(0,1)).unflatten(0,(b,n+2))
    query = key[:,:2].flatten(0,1)
    memory = key[:,None,2:].expand(-1,2,-1,-1).flatten(0,1)
    logp = index.weights(query,action.flatten(0,1),memory,past.flatten(0,1)).unflatten(0,(b,2))
    return logp.masked_fill(~F.pad(present,(1,0),value=True),-torch.inf).log_softmax(-1)


def loss(index,x,contrast_weight,keep):
    p = estimate(index,x["pixels"],x["action"],x["past"],x["present"])
    true = p[:,0].masked_fill(torch.isneginf(p[:,0]),0.)
    cross = -(true*x["target"]).sum(1)
    scores = x["scores"]
    total = torch.logsumexp(p+scores,2)
    gap = total[:,0]-total[:,1]
    old_gap = (scores[:,0,0]-scores[:,1,0]).clamp(0,4)
    risk = scores[:,0].amax(1)-total[:,0]
    rival = F.softplus(-gap)*contrast_weight+keep*(old_gap-gap).relu()*old_gap.clamp_max(1)
    return (cross+.05*risk+rival*x["distinct"]).mean()


def save(net,dst,practice,parent):
    if dst.exists() or dst.is_symlink():
        raise FileExistsError("keep the earlier result")
    rec = dict(spec=asdict(net.index.c),params=sum(p.numel() for p in net.index.parameters()),
               code=experience.digest(recall.__file__))
    ref = dict(spec=asdict(net.spec),code=experience.digest(focus.__file__),
               motion=experience.digest(relation.__file__))
    meta = dict(**world_fit.brief(net.base),recall=rec,aperture=ref,practice=practice,parent=parent)
    save_file(net.state_dict(),str(dst),metadata={"info":json.dumps(meta)})
    return dict(meta,digest=experience.digest(dst))


def report(index):
    w = index.look.coefficients().detach().view(12,24).square()
    y,x = torch.meshgrid(torch.arange(-6,6),torch.arange(-12,12),indexing="ij")
    def radius(p):
        return round(float(((p*(x*x+y*y)).sum()/p.sum()).sqrt()),5)
    top = w.flatten().argsort(stable=True,descending=True)[:index.look.count]
    mask = torch.zeros_like(w).flatten()
    mask[top] = 1
    return dict(learned_radius=radius(w),stored_radius=radius(mask.view_as(w)*w),
                inside=int(((x*x+y*y).flatten()[top]<=16).sum()),
                temperature=float(index.temperature.detach().exp()))


def train(args):
    start = time.monotonic()
    actor,meta = world_fit.load(args.parent)
    torch.manual_seed(args.seed)
    net = focus.World(actor.base,actor.index.c,focus.Spec(pixels=args.pixels))
    index = net.index
    index.residual.requires_grad_(False)
    index.activity_scale.requires_grad_(False)
    x,records = practice(args.inputs,args.raw,meta["digest"],net.limit)
    if not (actor.index.activity_scale==index.activity_scale and actor.index.residual==index.residual):
        raise ValueError("changed sensory components")
    index.look.count = 288
    if args.flat:
        index.look.profile.requires_grad_(False)
    else:
        index.look.profile.requires_grad_(True)
    opt = torch.optim.AdamW([{"params":index.look.parameters()},{"params":index.rank.parameters()},
                             {"params":[index.temperature,index.offset]}],weight_decay=.002)
    gen = torch.Generator().manual_seed(args.seed+73)
    history = []
    for t in range(args.steps):
        if t==3*args.steps//4:
            index.look.count = net.spec.pixels
            index.look.profile.requires_grad_(False)
        rows = torch.randint(len(x["target"]),(48,),generator=gen)
        scale = min(1,(t+1)/20)*(.15+.85*math.cos(math.pi*.5*t/args.steps)**2)
        for group,rate in zip(opt.param_groups,(.025,.003,.004)):
            group["lr"] = rate*scale
        opt.zero_grad(set_to_none=True)
        value = loss(index,{k:v[rows] for k,v in x.items()},args.strength,args.keep)
        value.backward()
        torch.nn.utils.clip_grad_norm_(index.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (t+1)%250==0 or t in (0,args.steps-1):
            stats = report(index)
            history.append([t+1,float(value.detach()),stats])
            print(t+1,stats["learned_radius"],stats["stored_radius"],file=sys.stderr,flush=True)
    info = dict(steps=args.steps,batch=48,seed=args.seed,flat=args.flat,inputs=records,
                objective="gain and contrast with a shared aperture",
                strength=args.strength,keep=args.keep,training=experience.digest(__file__),
                rivals=experience.digest(contrast.__file__))
    stored = save(net,args.out,info,meta["digest"])
    restored,_ = world_fit.load(args.out)
    sample = [x[k][:32] for k in ("pixels","action","past","present")]
    if not torch.equal(estimate(index,*sample),estimate(restored.index,*sample)):
        raise RuntimeError("inconsistent checkpoint")
    return dict(weights=stored,profile=report(index),history=history,seconds=time.monotonic()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("inputs",nargs="+",type=Path)
    p.add_argument("--raw",nargs="+",type=Path,required=True)
    p.add_argument("--strength",type=float,default=.5)
    p.add_argument("--keep",type=float,default=.5)
    p.add_argument("--steps",type=int,default=1400)
    p.add_argument("--seed",type=int,default=23191)
    p.add_argument("--pixels",type=int,default=48)
    p.add_argument("--flat",action="store_true")
    args = p.parse_args()
    if (args.out.exists() or args.out.is_symlink() or not 8<=args.steps<=20000 or
            not 0<=args.strength<=10 or not 0<=args.keep<=10 or args.flat and args.pixels!=288):
        raise ValueError("invalid training condition or existing result")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(train(args),indent=2,allow_nan=False))
