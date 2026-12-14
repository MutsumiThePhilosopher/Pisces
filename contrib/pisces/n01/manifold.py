"""Unsupervised, bounded post-training smoothing of a continuous language read.

High-level working features may drift when wording or identity changes.
Fit a small spherical codebook to working states of training histories only.
No answer, policy logits, person index, text or retrieval table is retained.
The intervention affects only the LM READ. It cannot improve the resolver's
choice of evidence, and it must preserve the exact zero-input control.
"""
import argparse
import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch.nn import functional as F

from .backbone import file_id,resources
from .event_fit import load_model,projected
from .event_data import training
from .lessons import attach,sampled
from .native import Interface
from .semantic import read_file


@torch.no_grad()
def fit(x,count,seed,iterations=30):
    if (x.ndim!=2 or not torch.isfinite(x).all() or (x.norm(dim=1)==0).any() or
            not 1<=count<=len(x) or iterations<1):
        raise ValueError("invalid training state matrix")
    rng = torch.Generator().manual_seed(seed)
    u = F.normalize(x,dim=1)
    # Seed by farthest coverage without requiring a known number of task classes.
    centers = u[torch.randint(len(u),(1,),generator=rng)]
    while len(centers)<count:
        nearest = (u@centers.T).max(1).values
        centers = torch.cat((centers,u[nearest.argmin()][None]),0)
    for _ in range(iterations):
        hard = (u@centers.T).argmax(1)
        assignments = F.one_hot(hard,count).float()
        sizes = assignments.sum(0)
        if not sizes.min()>0:
            raise ValueError("empty training cluster")
        means = (assignments.T@x)/sizes[:,None]
        centers = F.normalize(means,dim=1)
    return means,sizes


def attract(x,centers,sharpness,residual):
    if (x.ndim!=2 or centers.ndim!=2 or x.size(1)!=centers.size(1) or
            not 0<=residual<=1 or not 0<sharpness<=100):
        raise ValueError("invalid read transformation")
    norms = x.norm(dim=1,keepdim=True)
    similarities = F.normalize(x,dim=1)@F.normalize(centers,dim=1).T
    weights = (similarities*sharpness).softmax(1)
    return x*residual+(norms>0)*(1.-residual)*(weights@centers)


class Smoothed(Interface):
    def __init__(self,adapter,centers,sharpness,residual):
        super().__init__(adapter.c)
        self.load_state_dict(adapter.state_dict(),strict=True)
        self.register_buffer("centers",centers)
        self.sharpness = sharpness
        self.residual = residual

    def project(self,x):
        return super().project(attract(x,self.centers,self.sharpness,self.residual))


def mount(adapter,path,resolver,sharpness=14.,residual=.10):
    with safe_open(path,framework="pt") as f:
        m = json.loads(f.metadata()["protocol"])
        if file_id(resolver)!=m["resolver"] or m["program"]!=file_id(__file__) or f.keys()!=["centers"]:
            raise ValueError("incompatible codebook")
    centers = load_file(str(path))["centers"]
    if centers.shape!=(m["count"],adapter.c.hidden) or not torch.isfinite(centers).all():
        raise ValueError("invalid centroids")
    wrapper = Smoothed(adapter,centers,sharpness,residual)
    return wrapper.eval().requires_grad_(False),dict(codebook=file_id(path),residual=residual,sharpness=sharpness,
                                                   anchors_bytes=centers.numel()*centers.element_size())


@torch.no_grad()
def collect(model,data,design):
    obs,ques = projected(model,data)
    batches = []
    # No evidence labels or outcomes are consulted by the collector.
    for history,questions in design:
        visible = history.observed()
        row = [data.index[t] for t,_ in visible]
        dt = torch.tensor([[delta for _,delta in visible]])
        n = model.c.slots-len(row)
        state = model.memory.packed(F.pad(obs[row][None],(0,0,n,0)),
                                    F.pad(dt,(n,0)),F.pad(torch.ones_like(dt,dtype=torch.bool),(n,0)))
        q = ques[[data.index[q.text] for q in questions]][None]
        batches.append((state,q))
    if not batches:
        raise ValueError("empty training set")
    states,queries = [torch.cat(group) for group in zip(*batches)]
    return torch.cat([model(s,q).context for s,q in zip(states.split(64),queries.split(64),strict=True)])


def run(args):
    if args.output.exists():
        raise FileExistsError("preserve codebooks")
    torch.set_num_threads(args.threads)
    train = read_file(args.training,"fit")
    net,meta = load_model(args.resolver,train.revision)
    if file_id(args.training)!=meta["fit_sha256"]:
        raise ValueError("other training data")
    if args.lessons:
        if meta.get("lesson_data")!=file_id(args.lessons):
            raise ValueError("other lessons")
        train = attach(args.lessons,train)
    design = sampled if args.lessons else training
    x = collect(net,train,design(args.seed,args.histories)).flatten(0,1)
    centers,sizes = fit(x,args.count,args.seed)
    record = dict(program=file_id(__file__),resolver=file_id(args.resolver),train=file_id(args.training),
                  lesson_data=file_id(args.lessons) if args.lessons else None,count=args.count,seed=args.seed,
                  training_rows=len(x),sizes=sizes.tolist(),retained_bytes=centers.numel()*centers.element_size(),
                  answers_accessed=False)
    save_file({"centers":centers},str(args.output),metadata={"protocol":json.dumps(record)})
    return dict(protocol=record,digest=file_id(args.output),resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for field in ("training","resolver","output"):
        cli.add_argument(field,type=Path)
    cli.add_argument("--lessons",type=Path)
    cli.add_argument("--count",type=int,default=32)
    cli.add_argument("--seed",type=int,default=71031)
    cli.add_argument("--histories",type=int,default=1024)
    cli.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
