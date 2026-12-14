"""One inference turn. Reads only a current text batch and named latent states."""
import argparse
import json
from pathlib import Path
import time

from safetensors.torch import save_file,load_file
import torch

from .backbone import file_id,resources
from .file_cell import restore
from .file_cues import encoder,options


def valid(inputs,names,kinds,n):
    expected = {f"{name}.{kind}" for name in names for kind in kinds}
    if (set(inputs)!=expected or any(x.dtype!=torch.float32 or x.ndim!=2
            or x.size(0)!=n or not x.isfinite().all() for x in inputs.values())):
        raise ValueError("latent handoff mismatch")


def process(model,phase,features,states):
    if phase==0:
        return dict(main=model.first(features))
    if any(v.size(1)!=model.d for v in states.values()):
        raise ValueError("invalid state width")
    before = states["main"]
    if phase==1:
        return dict(main=model.later(before,features),
                    swap_prior=model.later(states["swap_prior"],features),
                    notice_only=model.later(torch.zeros_like(before),features),
                    no_notice=before)
    if phase!=2:
        raise ValueError("only three turns")
    results = {key:model.choose(state,features) for key,state in states.items()}
    results["no_question"] = model.choose(before,features,read=False)
    results["clear"] = model.choose(torch.zeros_like(before),features)
    return {name+"."+field:x for name,v in results.items() for field,x in v._asdict().items()}


@torch.no_grad()
def run(args,observer=None):
    start = time.perf_counter()
    torch.set_num_threads(args.threads)
    phase = args.stage
    if (args.output.exists() or (phase==0)!=(args.prior is None)
            or not 1<=len(args.weights)<=8):
        raise ValueError("new output, models and appropriate handoff required")
    text = json.loads(args.cue.read_bytes())
    if not isinstance(text,list) or not text or not all(type(t)==str and 0<len(t)<=250 for t in text):
        raise ValueError("plain current text required")
    names = [f"m{i}" for i in range(len(args.weights))]
    data = {} if phase==0 else load_file(str(args.prior))
    valid(data,names,[(),("main","swap_prior"),("main","swap_prior","notice_only","no_notice")][phase],len(text))
    observe = encoder(args) if observer is None else observer
    ready = time.perf_counter()
    features = observe(text)
    seen = time.perf_counter()
    output = {}
    for name,checkpoint in zip(names,args.weights,strict=True):
        model,_ = restore(checkpoint,observe.info)
        states = {k.split(".",1)[1]:v for k,v in data.items() if k.startswith(name+".")}
        result = process(model,phase,features,states)
        for k,v in result.items():
            if not v.isfinite().all():
                raise ValueError("nonfinite output")
            output[name+"."+k] = v.float().contiguous().clone()
    save_file(output,str(args.output))
    sizes = {key:v.size(1)*v.element_size() for key,v in output.items()}
    return dict(stage=phase,cue=file_id(args.cue),models=[file_id(p) for p in args.weights],
                prior=None if phase==0 else file_id(args.prior),output=file_id(args.output),
                program=file_id(__file__),encoder=observe.info,n=len(text),distinct=len(set(text)),
                bytes_per_field=sizes,resources=resources(),backend=getattr(observe,"backend",None),
                seconds=dict(startup=ready-start,encode=seen-ready,total=time.perf_counter()-start))


def parser():
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",type=int,choices=range(3))
    cli.add_argument("cue",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("weights",nargs="+",type=Path)
    cli.add_argument("--prior",type=Path)
    options(cli)
    return cli


if __name__=="__main__":
    cli = parser()
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
