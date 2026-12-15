"""Train only the graph, keep the observation encoder and motor learner fixed."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

from safetensors.torch import save_file
import torch

from . import experience,recall,relation,relation_data as data,world_fit


def evaluate(graph,batch,weight=.05):
    y = batch["target"]
    scores = batch["scores"]
    visible = {k:v for k,v in batch.items() if k not in ("scores","target")}
    logp = graph(visible)
    safe = torch.where(torch.isneginf(logp),0.,logp)
    cross = -(safe*y).sum(1)
    predicted = torch.logsumexp(scores+logp,1)
    risk = scores.amax(1)-predicted
    return (cross+weight*risk).mean(),torch.stack([cross,predicted/16,logp[:,0].exp()],1).detach()


@torch.inference_mode()
def describe(graph,x):
    rows = []
    for i in range(0,len(x["target"]),64):
        rows.append(evaluate(graph,{k:v[i:i+64] for k,v in x.items()})[1])
    values = torch.cat(rows).double().mean(0).tolist()
    return dict(zip(("cross_entropy","log_score","base_probability"),values))


def save(net,dst,parent,practice):
    if dst.exists() or dst.is_symlink():
        raise FileExistsError("use a new checkpoint")
    def entry(module,source):
        return dict(spec=asdict(module.c),code=experience.digest(source.__file__),
                    params=sum(p.numel() for p in module.parameters()))
    meta = dict(**world_fit.brief(net.base),graph=entry(net.graph,relation),recall=entry(net.index,recall),
                practice=practice,parent=parent)
    save_file(net.state_dict(),str(dst),metadata={"info":json.dumps(meta)})
    return dict(meta,digest=experience.digest(dst))


def train(args):
    started = time.monotonic()
    torch.manual_seed(args.seed)
    spec = relation.Spec(width=args.width,layers=args.layers,heads=args.heads,workspace=args.workspace,
                         neighbors=args.neighbors,spatial=not args.blind,look_back=not args.local)
    net,parent = data.actor(args.parent,spec)
    x,sources = data.read(args.source,parent,"train")
    dev,held = data.read(args.dev,parent,"dev")
    if any(a["seed"]==b["seed"] or a["source"]==b["source"] for a in sources for b in held):
        raise ValueError("train/dev collision")
    graph = net.graph
    before = describe(graph,dev)
    opt = torch.optim.AdamW(graph.parameters(),lr=args.rate,weight_decay=.003)
    gen = torch.Generator().manual_seed(args.seed+73)
    history = []
    for t in range(args.steps):
        rows = torch.randint(len(x["target"]),(args.batch,),generator=gen)
        scale = min(1,(t+1)/40)*(.1+.9*math.cos(math.pi*.5*t/args.steps)**2)
        opt.param_groups[0]["lr"] = args.rate*scale
        opt.zero_grad(set_to_none=True)
        value,_ = evaluate(graph,{k:v[rows] for k,v in x.items()},args.mixture)
        value.backward()
        torch.nn.utils.clip_grad_norm_(graph.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if t in (0,args.steps-1) or (t+1)%200==0:
            row = [t+1,round(float(value.detach()),6),round(time.monotonic()-started,3)]
            history.append(row)
            print(*row,file=sys.stderr,flush=True)
    after = describe(graph,dev)
    info = dict(inputs=sources,seed=args.seed,steps=args.steps,batch=args.batch,
                objective="image gain and conditional joint score",mixture=args.mixture,rate=args.rate,
                training=experience.digest(__file__),features=data.signature())
    record = save(net,args.out,parent,info)
    loaded,_ = world_fit.load(args.out)
    if after!=describe(loaded.graph,dev):
        raise RuntimeError("graph changes after loading")
    return dict(weights=record,before=before,after=after,training=describe(graph,x),controls=held,
                checkpoints=history,seconds=time.monotonic()-started)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("source",nargs="+",type=Path)
    p.add_argument("--dev",nargs="+",type=Path,required=True)
    for key,default in dict(width=48,layers=2,heads=3,neighbors=4,workspace=2,
                            seed=23191,steps=1400,batch=48).items():
        p.add_argument("--"+key,type=int,default=default)
    p.add_argument("--rate",type=float,default=.0015)
    p.add_argument("--mixture",type=float,default=.05)
    p.add_argument("--blind",action="store_true",help="remove relative positions")
    p.add_argument("--local",action="store_true",help="do not revisit old locations on the current field")
    args = p.parse_args()
    if (not 1<=args.steps<=20000 or not 1<=args.batch<=512 or
            not 0<=args.mixture<=1 or not 0<args.rate<.1 or args.out.exists() or args.out.is_symlink()):
        raise ValueError("invalid budget or output")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(train(args),indent=2,allow_nan=False))
