"""Estimate consequences of checking two tools, then test one actual decision at a time."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from .backbone import file_id,resources
from .consult import Cost,Forecaster,loss_terms
from .consult_score import evaluate
from .event_fit import load_model
from .recheck import Decoder,intervene
from .semantic import read_file
from .service import generate


def programs():
    return {k:file_id(Path(__file__).with_name(k+".py"))
            for k in ("service","consult","recheck","consult_fit","consult_score")}


def restore(path,resolver):
    with safe_open(path,framework="pt") as f:
        meta = json.loads(f.metadata()["settings"])
    if meta["resolver"]!=file_id(resolver) or meta["programs"]["consult"]!=programs()["consult"]:
        raise ValueError("different prediction or action model")
    net = Forecaster(meta["d"])
    net.load_state_dict(load_file(str(path)),strict=True)
    return net.eval().requires_grad_(False),meta


def fit(view,experience,seed,steps):
    torch.manual_seed(seed)
    net = Forecaster(view.uncertainty.size(1))
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0005)
    progress = []
    weights = torch.tensor([1.,1.,2.,1.,1.])
    for j in range(1,steps+1):
        idx = torch.randint(0,len(view.time),(128,))
        sample = view.subset(idx)
        raw = net(sample)
        parts = loss_terms(raw,sample,experience.subset(idx))
        opt.zero_grad(set_to_none=True)
        (weights@parts).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if j==1 or j%250==0 or j==steps:
            metrics = [round(float(x),5) for x in parts.detach()]
            progress.append([j,metrics])
            print(j,metrics,file=sys.stderr,flush=True)
    return net,progress


def run(args):
    if args.output.exists():
        raise FileExistsError("preserve prior models")
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    train = read_file(args.training,"fit")
    dev = read_file(args.development,"dev")
    fixed,m = load_model(args.resolver,train.revision)
    if (m["fit_sha256"]!=file_id(args.training) or m["dev_sha256"]!=file_id(args.development)
            or train.revision!=dev.revision):
        raise ValueError("other feature data")
    decoder = Decoder(fixed,train)
    examples = list(generate("fit",args.examples,args.histories))
    observed = decoder.receive(examples)
    experience = intervene(decoder,examples,observed)
    net,progress = fit(observed.view,experience,args.seed,args.steps)
    cost = Cost()
    specification = dict(programs=programs(),base=m["model"],resolver=file_id(args.resolver),steps=args.steps,
                         parameters=sum(p.numel() for p in net.parameters()),d=net.d,cost=asdict(cost),
                         fit=args.histories,dev=args.trials,seed=args.seed,examples=args.examples,
                         evaluation=args.evaluation,threads=args.threads,optimizer="AdamW + cosine",
                         training="All three forks. Frozen calendar. One-step outcome supervision.",
                         scope="Generated language and simulated service times. One request maximum.",
                         metrics=["validity","status","duration","change","alternative"])
    save_file(net.state_dict(),str(args.output),metadata={"settings":json.dumps(specification)})
    policy,_ = restore(args.output,args.resolver)
    dev_decoder = Decoder(fixed,dev)
    summaries = {}
    for mechanism in ("normal","delayed_sync","local_repaired"):
        cases = list(generate("dev",args.evaluation,args.trials,mechanism))
        summaries[mechanism] = evaluate(dev_decoder,policy,cases,cost)
    return dict(protocol=specification,estimates=summaries,training=progress,
                checkpoint=file_id(args.output),seconds=round(time.perf_counter()-start,3),resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for name in ("resolver","training","development","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--seed",type=int,default=33077)
    cli.add_argument("--examples",type=int,default=317293)
    cli.add_argument("--evaluation",type=int,default=619907)
    cli.add_argument("--histories",type=int,default=6144)
    cli.add_argument("--trials",type=int,default=1024)
    cli.add_argument("--steps",type=int,default=1600)
    cli.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
