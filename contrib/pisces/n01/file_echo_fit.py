"""Calibrate a strict semantic transition without any held observations."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

from . import file_cell,file_echo,file_cues
from .backbone import file_id,load,reset,resources
from .bridge import Passage
from .file_grains import Glyphs


def materials(actor,sensor,k):
    rows,events,_ = file_cues.forms("fit")
    first = actor.first(sensor(rows))
    ids = file_echo.examples(first,k)
    initial = first[ids].repeat_interleave(len(events),0)
    lines = list(events)*len(ids)
    goal = actor.later(initial,sensor(lines))
    return initial,lines,goal


@torch.no_grad()
def calibrate(args,net,pipe,teacher,sensor):
    old,notices,target = materials(teacher,sensor,args.anchors)
    captured,n = file_echo.encode(net,pipe,old,notices,args.batch,capture=True)
    error = net.regress(captured,target,args.penalty)
    return dict(sampled=len(notices),distinct=n,anchors=args.anchors,training_error=error,
                penalty=args.penalty,source=file_id(__file__),parent_state="later without a question",
                condition="only the middle and last WRITE states leave the backbone")


@torch.no_grad()
def validate(net,pipe,teacher,sensor,batch):
    held = file_cell.Desks.dev(373553,96)
    a,b,c = zip(*held.texts,strict=True)
    old = teacher.first(sensor(a))
    later = teacher.later(old,sensor(b))
    h,n = file_echo.encode(net,pipe,old,b,batch)
    cleared,m = file_echo.encode(net,pipe,torch.zeros_like(old),b,batch)
    q = sensor(c)
    def measure(state):
        return file_cell.assess(teacher.choose(state,q),held.labels,held.conditions)
    return dict(full=measure(h),notice_only=measure(cleared),independent=measure(later),
                replaced=measure(old),samples=[n,m],normalized_error=float((later-h).square().mean()/later.var()))


@torch.no_grad()
def run(args):
    start = time.perf_counter()
    args.folder.mkdir(mode=0o700,exist_ok=False)
    sensor = Glyphs()
    processor,model,spec = load(args.model,threads=args.threads)
    pipe = Passage(model,processor.tokenizer)
    runs = []
    for i,path in enumerate(args.controllers):
        reset(model)
        teacher,cfg = file_cell.restore(path,sensor.info)
        clock = time.perf_counter()
        net = file_echo.Exchange(file_echo.Spec(teacher.d,spec["width"],pipe.scale,args.seed+i*997,
                                               strength=args.strength))
        data = calibrate(args,net,pipe,teacher,sensor)
        checkpoint = args.folder/f"m{i}.safetensors"
        record = file_echo.preserve(net,checkpoint,spec["revision"],path,data)
        fresh,_ = file_echo.restore(checkpoint,spec["revision"],path)
        record["fit_seconds"] = time.perf_counter()-clock
        print(i,"fit",data["distinct"],data["training_error"],record["fit_seconds"],file=sys.stderr,flush=True)
        record["development"] = validate(fresh,pipe,teacher,sensor,args.batch)
        record["seconds"] = time.perf_counter()-clock
        record["controller_seed"] = cfg["seed"]
        print(i,"dev",record["development"]["full"]["paired"],record["seconds"],file=sys.stderr,flush=True)
        runs.append(record)
    return dict(base=spec,training=runs,resources=resources(),elapsed=time.perf_counter()-start,
                scope="Calibration and development. The initial and question turns use a compact controller, not the LM.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("folder",type=Path)
    cli.add_argument("controllers",type=Path,nargs="+")
    cli.add_argument("--seed",type=int,default=1794113)
    cli.add_argument("--anchors",type=int,default=6)
    cli.add_argument("--batch",type=int,default=12)
    cli.add_argument("--threads",type=int,default=1)
    cli.add_argument("--strength",type=float,default=.75)
    cli.add_argument("--penalty",type=float,default=.005)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
