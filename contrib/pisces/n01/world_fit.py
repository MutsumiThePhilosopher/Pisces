"""Self-supervised state prediction. No access to programs, profile indicators or action labels."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import experience,world


def config():
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("source",type=Path,nargs="+")
    p.add_argument("--steps",type=int,default=1400)
    p.add_argument("--seed",type=int,default=6197)
    p.add_argument("--batch",type=int,default=12)
    p.add_argument("--span",type=int,default=7)
    p.add_argument("--slots",type=int,default=6)
    p.add_argument("--width",type=int,default=32)
    p.add_argument("--memory",type=int,default=0)
    p.add_argument("--branches",type=int,default=4)
    p.add_argument("--evidence",type=float,default=16.)
    p.add_argument("--rate",type=float,default=.0025)
    p.add_argument("--threads",type=int,default=2)
    return p


def brief(net):
    return dict(spec=asdict(net.c),parameters=sum(p.numel() for p in net.parameters()),
                dynamics=experience.digest(world.__file__))


def save(net,settings,dst):
    if dst.exists() or dst.is_symlink():
        raise FileExistsError("weights exist")
    data = dict(**brief(net),practice=settings)
    save_file(net.state_dict(),str(dst),metadata={"info":json.dumps(data)})
    return dict(data,digest=experience.digest(dst))


def load(path):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["info"])
        if "aperture" in meta:
            from . import focus,relation
            if ("recall" not in meta or "graph" in meta or
                    meta["aperture"]["code"]!=experience.digest(focus.__file__) or
                    meta["aperture"]["motion"]!=experience.digest(relation.__file__)):
                raise ValueError("incompatible focus predictor")
        if "graph" in meta:
            from . import relation
            if "recall" not in meta or meta["graph"]["code"]!=experience.digest(relation.__file__):
                raise ValueError("incompatible relation computation")
        if "recall" in meta:
            from . import recall
            if meta["recall"]["code"]!=experience.digest(recall.__file__):
                raise ValueError("incompatible experience index")
        net = world.World(world.Spec(**meta["spec"]))
        if any(meta[k]!=v for k,v in brief(net).items()):
            raise ValueError("incompatible dynamics")
        if "graph" in meta:
            net = relation.World(net,recall.Spec(**meta["recall"]["spec"]),
                                 relation.Spec(**meta["graph"]["spec"]))
        elif "aperture" in meta:
            net = focus.World(net,recall.Spec(**meta["recall"]["spec"]),
                              focus.Spec(**meta["aperture"]["spec"]))
        elif "recall" in meta:
            net = recall.World(net,recall.Spec(**meta["recall"]["spec"]))
        net.load_state_dict({k:f.get_tensor(k) for k in f.keys()})
    if any(not p.isfinite().all() for p in net.parameters()):
        raise ValueError("nonfinite weights")
    return net.eval().requires_grad_(False),dict(meta,digest=experience.digest(path))


def sample(dataset,batch,span,gen):
    n,t = dataset["motor"].shape[:2]
    which = torch.randint(n,(batch,1),generator=gen)
    offset = torch.randint(t-span+1,(batch,1),generator=gen)
    steps = offset+torch.arange(span+1)[None,:]
    return {k:v[which,steps if k=="view" else steps[:,:-1]] for k,v in dataset.items()}


def loss(net,x):
    field,motor = x["view"],x["motor"]
    state = net.begin(field[:,0])
    scores,errors,displacement = [],[],[]
    duration = motor.new_full((len(motor),),.08)
    for i in range(motor.size(1)):
        pred = net.forecast(state,motor[:,i],duration)
        reading,mask = x["reading"][:,i],x["mask"][:,i]
        state,update = net.learn(state,pred,reading,mask,field[:,i+1],x["dt"][:,i])
        scores.append(update.score)
        delta = (pred.mean()-reading).abs()*mask
        errors.append(delta[...,0].mean())
        displacement.append(delta[...,1:3].sum()/mask[...,1:3].sum().clamp_min(1))
    # A small point-prediction loss keeps changes visible beside nearly static channels.
    score = torch.stack(scores).mean()
    absolute = torch.stack(errors).mean()
    motion = torch.stack(displacement).mean()
    return -score+.2*absolute+.12*motion,torch.stack([score,absolute,motion]).detach()


def train(args):
    started = time.monotonic()
    if args.out.exists() or args.out.is_symlink() or not 1<=args.span<=12 or args.steps<1:
        raise ValueError("need a new output path and a bounded sequence length")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    data,manifest = experience.read(args.source,"train")
    spec = world.Spec(slots=args.slots,width=args.width,branches=args.branches,
                      evidence=args.evidence,memory=args.memory)
    net = world.World(spec)
    gen = torch.Generator().manual_seed(args.seed+143)
    opt = torch.optim.AdamW(net.parameters(),lr=args.rate,weight_decay=.001)
    batches,history = [],[]
    for i in range(args.steps):
        ratio = (i+1)/args.steps
        rate = args.rate*min(1,(i+1)/35)*(.2+.8*math.cos(math.pi*.5*ratio)**2)
        opt.param_groups[0]["lr"] = rate
        x = sample(data,args.batch,args.span,gen)
        opt.zero_grad(set_to_none=True)
        value,metrics = loss(net,x)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        batches.append(metrics)
        if (i+1)%100==0 or i+1 in (1,10,args.steps):
            record = [i+1,round(time.monotonic()-started,4),*torch.stack(batches).mean(0).tolist()]
            history.append(record)
            print(*[round(x,5) for x in record],file=sys.stderr,flush=True)
            batches.clear()
    setup = {k:v for k,v in vars(args).items() if k not in ("source","out")}
    settings = dict(**setup,inputs=manifest,algorithm=experience.digest(__file__))
    return dict(save(net,settings,args.out),history=history,elapsed=time.monotonic()-started)


if __name__=="__main__":
    print(json.dumps(train(config().parse_args()),indent=2,allow_nan=False))
