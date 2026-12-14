"""Fit the same measured-time forecaster with and without self observations."""
import argparse
import json
from pathlib import Path
from time import monotonic

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from . import pace,pace_data
from .backbone import file_id,resources
from .pace_data import BATCHES,SPANS
from .pace import Timing,pick


def load(path,paths):
    with safe_open(path,framework="pt") as f:
        settings = json.loads(f.metadata()["settings"])
    if (settings["source"]!=file_id(pace.__file__) or settings["study"]!=pace_data.observation(paths)
            or settings["trainer"]!=file_id(__file__)):
        raise ValueError("incompatible timing observations")
    pair = torch.nn.ModuleList([Timing(),Timing(False)])
    pair.load_state_dict(load_file(path))
    return pair.eval().requires_grad_(False),settings


def run(args):
    if args.output.exists() or not 1<=args.steps<=4000:
        raise ValueError("one bounded training run")
    torch.set_num_threads(1)
    start = monotonic()
    study = json.loads(args.observations.read_bytes())
    if (study["study"]!=pace_data.observation(args.paths) or study["split"]!="fit" or
            len(study["rows"])!=study["n"]):
        raise ValueError("missing or mismatched practice")
    rows = study["rows"]
    x = torch.tensor([r["x"] for r in rows])
    y = torch.tensor([[r["y"]["ms"],r["y"]["cpu"]] for r in rows])
    if not (torch.isfinite(y)&(y>0)).all():
        raise ValueError("invalid times")
    masks = [torch.tensor([r["y"]["count"]==n for r in rows]) for n in BATCHES]
    fallback = [float(y[mask,1].median()) for mask in masks]
    fixed = {}
    for deadline in SPANS:
        prob = torch.stack([(y[mask,0]<=deadline).float().mean() for mask in masks])
        fixed[str(deadline)] = pick(prob)
    pair = torch.nn.ModuleList()
    losses = []
    for telemetry in (True,False):
        torch.manual_seed(args.seed)
        model = Timing(telemetry)
        model.normalize(x)
        optimizer = torch.optim.AdamW(model.parameters(),lr=.003)
        order = torch.Generator().manual_seed(args.seed+9)
        progress = []
        for k in range(args.steps):
            ix = torch.randint(len(x),(128,),generator=order)
            loss = model.loss(x[ix],y[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            if (k+1)%200==0 or k+1==args.steps:
                progress.append(float(loss.detach()))
        losses.append(progress)
        pair.append(model.eval().requires_grad_(False))
    settings = dict(source=file_id(pace.__file__),trainer=file_id(__file__),study=study["study"],
                    data=file_id(args.observations),seed=args.seed,steps=args.steps,cpu=fallback,
                    fixed=fixed,fit=len(rows),parameters=[sum(p.numel() for p in m.parameters()) for m in pair])
    save_file(pair.state_dict(),args.output,metadata={"settings":json.dumps(settings)})
    load(args.output,args.paths)
    return dict(settings=settings,loss=losses,weights=file_id(args.output),elapsed=monotonic()-start,
                resources=resources())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths",type=Path,nargs=5)
    p.add_argument("observations",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--seed",type=int,default=11712)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
