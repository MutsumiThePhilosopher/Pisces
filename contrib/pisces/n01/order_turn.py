"""One stage of an ordered reading, started anew without previously seen text."""
import argparse
import json
from pathlib import Path
import time

from safetensors.torch import load_file,save_file
import torch

from .backbone import file_id,resources
from .file_order_data import glyphs
from .file_turn import valid
from .order_cell import restore


def step(net,phase,current,states):
    if phase==0:
        return dict(main=net.first(current))
    if phase==1:
        before = states["main"]
        return dict(main=net.second(before,current),
                    discard_first=net.second(torch.zeros_like(before),current),
                    swap_first=net.second(states["swap_prior"],current),
                    no_update=before[:,:net.c.hidden],
                    no_trace=net.second(before,current,recall=False))
    if phase!=2:
        raise ValueError("three turns")
    estimates = {k:net.last(v,current) for k,v in states.items()}
    estimates["ignore_request"] = net.last(states["main"],current,read=False)
    estimates["clear"] = net.last(torch.zeros_like(states["main"]),current)
    return {f"{k}.{field}":v for k,choice in estimates.items() for field,v in choice._asdict().items()}


@torch.no_grad()
def run(args):
    begin = time.perf_counter()
    torch.set_num_threads(1)
    if args.output.exists() or (args.stage==0)!=(args.prior is None):
        raise ValueError("wrong stage or existing output")
    lines = json.loads(args.cue.read_bytes())
    if not isinstance(lines,list):
        raise ValueError("text list")
    inputs = glyphs(lines)
    incoming = load_file(str(args.prior)) if args.prior else {}
    names = [f"m{i}" for i in range(len(args.weights))]
    labels = [(),("main","swap_prior"),("main","discard_first","swap_first","no_update","no_trace")]
    valid(incoming,names,labels[args.stage],len(inputs))
    output = {}
    for name,p in zip(names,args.weights,strict=True):
        net,_ = restore(p)
        carried = {key.split(".")[1]:v for key,v in incoming.items() if key.startswith(name+".")}
        outcome = step(net,args.stage,inputs,carried)
        for k,v in outcome.items():
            if not torch.isfinite(v).all():
                raise ValueError("nonfinite output")
            output[name+"."+k] = v.clone().contiguous()
    save_file(output,str(args.output))
    return dict(stage=args.stage,cue=file_id(args.cue),models=[file_id(p) for p in args.weights],
                prior=file_id(args.prior) if args.prior else None,output=file_id(args.output),
                program=file_id(__file__),n=len(inputs),resources=resources(),
                main_bytes=[output[name+".main"].size(1)*4 for name in names] if args.stage<2 else [],
                seconds=time.perf_counter()-begin)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",type=int,choices=range(3))
    cli.add_argument("cue",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("weights",nargs="+",type=Path)
    cli.add_argument("--prior",type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
