"""Learn what distinctions to keep from measured action outcomes.

A controlled course varies one visible cue at a time across the same
contexts. For earlier cues, only actual file reads supervise a projection.
For the late prompt, only preference-conditioned actions supervise it.
The trained network carries no context table or outcome lookup at inference.
"""
import argparse
from itertools import product
import json
from pathlib import Path
import time

from safetensors import safe_open
from safetensors.torch import save_file,load_file
import torch
from torch import nn
from torch.nn import functional as F

from . import file_cell,file_cues,file_scene
from .backbone import file_id,resources
from .file_cell import Cell,Desks,Choice,objective,select,evaluate,matches
from .semantic import fingerprint


def curriculum():
    # Generator only. The representation learner receives shuffled
    # strings, executed outcomes and choices, never Scene attributes.
    f = "fit"
    axes = [len(file_scene.NAMES[f]),2,2,4,2,len(file_scene.PREPARE[f]),
            len(file_scene.REPORTS[f][0]),len(file_scene.QUESTION[f])]
    for title,side,op,event,pre,i,j,k in product(*(range(n) for n in axes)):
        yield file_scene.Scene(f,title,side,op,event,pre,(i,j,k))


def prepare(path):
    if path.exists():
        raise FileExistsError("preserve trials")
    started = time.perf_counter()
    captured = Desks.record(curriculum())
    lines = sum(file_cues.forms("fit"),())
    ids = {line:i for i,line in enumerate(lines)}
    order = torch.randperm(len(captured.texts),generator=torch.Generator().manual_seed(443715))
    assigned = captured.indices(ids)[:,order].contiguous()
    tensors = dict(indices=assigned,**select(captured.labels,order)._asdict())
    config = dict(scene=file_id(file_scene.__file__),version=file_id(__file__),
                  cues=fingerprint(lines),rows=len(order),seconds=time.perf_counter()-started)
    save_file(tensors,str(path),metadata={"details":json.dumps(config)})
    return dict(config=config,digest=file_id(path),resources=resources())


def arrange(index,sizes):
    """Use complete crossed exposures only. Order follows the visible strings."""
    n = len(sizes)
    if n!=3 or index.dtype!=torch.long or index.ndim!=2 or index.size(0)!=n or min(sizes)<2:
        raise ValueError("three stages of observed cues")
    rows = torch.zeros(index.size(1),dtype=torch.long)
    offset = 0
    for values,extent in zip(index,sizes,strict=True):
        if torch.any(values<offset) or torch.any(values>=offset+extent):
            raise ValueError("stimulus in wrong role")
        rows = rows*extent+values-offset
        offset += extent
    ranks,positions = torch.sort(rows)
    if not torch.equal(ranks,torch.arange(sizes[0]*sizes[1]*sizes[2])):
        raise ValueError("missing or duplicate counterfactual")
    return positions.reshape(*sizes)


def coordinates(effects,seed,width):
    """A randomized isometry of observable outcome contrasts, bounded by width."""
    if effects.ndim!=2 or not effects.isfinite().all():
        raise ValueError("finite outcome matrix")
    n = len(effects)
    target = effects.double()-effects.double().mean(0)
    gram = target@target.T/target.size(1)
    vals,basis = torch.linalg.eigh(gram)
    rank = min(int((vals>1.e-8).sum()),width)
    if rank<1:
        raise ValueError("no variation")
    b = basis[:,-rank:]*vals[-rank:].sqrt()
    generator = torch.Generator().manual_seed(seed)
    rotation = torch.linalg.qr(torch.randn(width,rank,dtype=b.dtype,generator=generator)).Q
    return b@rotation.T,rank


def projectors(grid,labels):
    """Earlier roles cannot use the answer, correct action or late prompt."""
    reads = labels.forecast[grid]
    if not torch.equal(reads,reads[:,:,:1].expand_as(reads)):
        raise ValueError("later preferences may not change what can be opened")
    physical = reads[:,:,0]
    chosen = F.one_hot(labels.action[grid],3).float()
    return (physical.flatten(1),physical.transpose(0,1).flatten(1),
            chosen.movedim(2,0).flatten(1))


@torch.no_grad()
def ridge(project,rows,effects,seed,penalty):
    if len(rows)!=len(effects) or penalty<=0:
        raise ValueError("positive regularizer and matching rows required")
    affine = project.map[0]
    width = affine.weight.size(0)
    x = (F.normalize(rows-project.origin,dim=-1)*rows.size(-1)**.5).flatten(1).double()
    x0 = x.mean(0)
    x -= x0
    y,rank = coordinates(effects,seed,width)
    k = x@x.T
    eye = torch.eye(len(k),dtype=k.dtype)
    coef = x.T@torch.linalg.solve(k+eye*(penalty*k.diag().mean()),y)
    bias = -x0@coef
    error = float((x@coef-y).square().mean()/y.square().mean())
    affine.weight.copy_(coef.T)
    affine.bias.copy_(bias)
    affine.requires_grad_(False)
    return dict(rank=rank,inputs=x.shape[1],outputs=y.shape[1],rows=len(y),
                relative_error=error,tests=effects.size(1))


def observations(path,ids,config):
    with safe_open(path,framework="pt") as f:
        info = json.loads(f.metadata()["details"])
    if (info["scene"]!=file_id(file_scene.__file__) or info["version"]!=file_id(__file__)
            or info["cues"]!=fingerprint(tuple(ids)) or config["material"]!=info["cues"]):
        raise ValueError("exposures do not match feature bank")
    data = load_file(str(path))
    grid = arrange(data["indices"],config["lengths"])
    return grid,data["indices"],Choice(*(data[k] for k in Choice._fields))


def train(args):
    started = time.perf_counter()
    if args.output.exists() or min(args.batch,args.steps,args.width)<1:
        raise ValueError("new target, positive dimensions")
    torch.manual_seed(args.seed)
    fit,ids,cfg = file_cues.read(args.fit,"fit")
    dev,dev_ids,dev_config = file_cues.read(args.dev,"dev")
    if cfg["encoder"]!=dev_config["encoder"]:
        raise ValueError("mismatched feature stages")
    grid,index,labels = observations(args.course,ids,cfg)
    held = Desks.dev(373553,96)
    shape = dict(channels=fit.size(1),input_width=fit.size(2),d=args.width)
    model = Cell(**shape)
    model.center(fit,cfg["lengths"])
    probes = []
    if args.estimate!="ordinary":
        targets = projectors(grid,labels)
        for i,rows in enumerate(fit.split(cfg["lengths"])):
            y = targets[i]
            if args.estimate=="mispaired":
                gen = torch.Generator().manual_seed(args.seed+53+i)
                y = y[torch.randperm(len(y),generator=gen)]
            probes.append(ridge(model.project[i],rows,y,args.seed+42+i,args.penalty))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=.002)
    track = []
    for step in range(1,args.steps+1):
        idx = torch.randint(len(labels.word),(args.batch,))
        outcome = model(*fit[index[:,idx]])
        chosen = select(labels,idx)
        loss = objective(outcome,chosen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if step in (1,10,30,80,args.steps) or step%100==0:
            track.append(dict(step=step,loss=float(loss.detach()),grad=float(norm),
                              train=matches(outcome,chosen).sum(0).tolist(),
                              dev=evaluate(model,dev,dev_ids,held)["full"]))
    config = dict(encoder=cfg["encoder"],version=file_cell.version(),shape=shape,seed=args.seed,
                  fit=file_id(args.fit),steps=args.steps,batch=args.batch,probes=probes,rate=.002,
                  program=file_id(__file__),penalty=args.penalty,method=args.estimate,course=file_id(args.course),
                  samples=grid.numel(),parameters=sum(p.numel() for p in model.parameters()),
                  gradient_parameters=sum(p.numel() for p in params),bytes_between_stages=4*model.d)
    save_file(model.state_dict(),str(args.output),metadata={"config":json.dumps(config)})
    fresh,_ = file_cell.restore(args.output,cfg["encoder"])
    return dict(config=config,training=track,weights=file_id(args.output),dev_seed=373553,
                development=evaluate(fresh,dev,dev_ids,held),dev_input=file_id(args.dev),
                columns=["class","both forecasts","selection","all"],
                scope="development only. Verified both actions for every training and development context.",
                elapsed=time.perf_counter()-started,resources=resources())


if __name__=="__main__":
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="operation",required=True)
    build = sub.add_parser("prepare")
    build.add_argument("target",type=Path)
    fit = sub.add_parser("train")
    for field in ("course","fit","dev","output"):
        fit.add_argument(field,type=Path)
    fit.add_argument("--estimate",choices=("ordinary","paired","mispaired"),default="paired")
    fit.add_argument("--seed",type=int,default=21401)
    fit.add_argument("--steps",type=int,default=300)
    fit.add_argument("--batch",type=int,default=48)
    fit.add_argument("--width",type=int,default=64)
    fit.add_argument("--penalty",type=float,default=.05)
    args = cli.parse_args()
    print(json.dumps(prepare(args.target) if args.operation=="prepare" else train(args),allow_nan=False,indent=2))
