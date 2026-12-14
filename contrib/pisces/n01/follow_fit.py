"""Learn the marginal value of checking from disjoint, real file operations."""
import argparse
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from . import follow,own_probe,investigation,discovery_actor,discovery_room
from .backbone import file_id,resources
from .discovery_actor import impressions
from .discovery_fit import restore
from .discovery_tools import Folder
from .follow import initial,signals,Value


def signature(model):
    return dict(forecast=file_id(model),source=file_id(follow.__file__),start=file_id(own_probe.__file__),
                room=file_id(discovery_room.__file__),problem=file_id(investigation.__file__),
                actor=file_id(discovery_actor.__file__))


def surface(path):
    model,tokenizer,meta = restore(path)
    return lambda probes: impressions(model,tokenizer,meta["scale"],probes)


def enter(item,predict,seed):
    with Folder() as app:
        receipts = [tuple(item.observation(app,name,i) for i in range(len(seq)))
                    for name,seq in (("past",item.visible.past),("recent",item.visible.recent))]
    return initial(item.visible.past+item.visible.recent,*receipts,predict,seed)


def payoff(mass,futures,receipt):
    # Vectorized copy of the two-choice-or-defer rule, used on training data.
    p = (mass@futures.T).view(len(mass),-1,2)
    valid = receipt.view(-1,2)
    score,slot = p.max(2)
    got = valid[torch.arange(len(valid)),slot]
    right = torch.where(score>=.5,got,~valid.any(1))
    cost = ((p-valid.float())**2).mean((1,2))
    return torch.stack([right.sum(1).float(),-cost*10],1)


def example(seed,predict):
    item = investigation.face(seed,"fit")
    case = enter(item,predict,seed)
    if case is None or not case.others:
        return None
    with Folder() as lab:
        seen = lab.contains(case.first.request,item.live)
        remaining = signals(case,seen)
        # Offline counterfactuals on practice episodes only. No record
        # incorporates two of these receipts into the same history.
        observations = [lab.contains(q,item.live) for q in remaining.probes]
        truth = [lab.contains(q,item.live) for q in item.future]
        n = lab.calls
    p = remaining.forecasts
    m = remaining.current[None]*torch.where(torch.tensor(observations)[:,None],p,1.-p)
    mass = torch.cat([remaining.current[None],F.normalize(m,p=1,dim=1)])
    future = predict(list(item.future))
    value = payoff(mass,future,torch.tensor(truth))
    return remaining.signals,value[1:]-value[:1],n


def collect(args):
    if args.output.exists() or not 256<=args.count<=32768:
        raise ValueError("new bounded practice file required")
    torch.set_num_threads(1)
    start = time.monotonic()
    predict = surface(args.model)
    x,y,sizes = [],[],[]
    cost = 0
    for k in range(args.count):
        pair = example(args.seed+k,predict)
        if pair is not None:
            xx,yy,paid = pair
            x.append(xx)
            y.append(yy)
            sizes.append(len(xx))
            cost += paid
        if (k+1)%512==0:
            print(k+1,len(x),sum(sizes),round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    a,b = torch.cat(x),torch.cat(y)
    meta = dict(signature=signature(args.model),builder=file_id(__file__),split="fit",
                windows=args.count,seed=args.seed,groups=len(sizes),examples=len(a),
                search_cost=cost,history_cost=args.count*16,width=a.size(1),
                better=int((b[:,0]>0).sum()),worse=int((b[:,0]<0).sum()))
    save_file(dict(x=a,y=b,sizes=torch.tensor(sizes)),args.output,metadata={"study":json.dumps(meta)})
    return dict(source=meta,data=file_id(args.output),elapsed=time.monotonic()-start,resources=resources())


def train(args):
    if args.output.exists() or args.practice is None or not 10<=args.steps<=3000:
        raise ValueError("one bounded training run required")
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    with safe_open(args.practice,framework="pt") as f:
        source = json.loads(f.metadata()["study"])
    if source["signature"]!=signature(args.model) or source["split"]!="fit":
        raise ValueError("wrong practice material")
    data = load_file(args.practice)
    x,y,sz = data["x"],data["y"],data["sizes"]
    if not (len(x)==len(y)==int(sz.sum())==source["examples"] and len(sz)==source["groups"]):
        raise ValueError("unmatched trials")
    model = Value(x.size(1))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.003)
    # Equal background weighting, including profiles with few testable options.
    offsets = sz.cumsum(0)-sz
    brief = []
    for k in range(1,args.steps+1):
        groups = torch.randint(len(sz),(256,))
        batch = offsets[groups]+(torch.rand(len(groups))*sz[groups]).long()
        error = model(x[batch])-y[batch]
        loss = (error[:,0].square()+.5*error[:,1].square()).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optimizer.step()
        if k%200==0 or k==args.steps:
            brief.append(dict(step=k,loss=float(loss.detach())))
    settings = dict(training=file_id(__file__),data=file_id(args.practice),study=source,seed=args.seed,
                    steps=args.steps,parameters=sum(p.numel() for p in model.parameters()))
    save_file(model.state_dict(),args.output,metadata={"settings":json.dumps(settings)})
    return dict(settings=settings,brief=brief,weights=file_id(args.output),
                elapsed=time.monotonic()-start,resources=resources())


def load(path,model):
    with safe_open(path,framework="pt") as f:
        settings = json.loads(f.metadata()["settings"])
    if settings["study"]["signature"]!=signature(model) or settings["study"]["split"]!="fit":
        raise ValueError("forecast changed")
    net = Value(settings["study"]["width"])
    net.load_state_dict(load_file(path))
    return net.eval().requires_grad_(False)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action",choices=["collect","train"])
    cli.add_argument("model",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--seed",type=int,default=437122)
    cli.add_argument("--count",type=int,default=12288)
    cli.add_argument("--practice",type=Path)
    cli.add_argument("--steps",type=int,default=1200)
    args = cli.parse_args()
    print(json.dumps((collect if args.action=="collect" else train)(args),indent=2,allow_nan=False))
