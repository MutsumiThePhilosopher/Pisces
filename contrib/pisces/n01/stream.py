"""Encode arrivals without old-text retrieval. The only handoff is one tensor.

Per-tick batching reuses the same Qwen encoding of identical current texts
across independent replicas. No embedding of any one message is cached
between ticks. The original source remains available to the evaluator only.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from .backbone import file_id,load,reset,resources
from .bridge import Passage
from .event_fit import load_model
from .semantic import Survey,batches


def memory_id(memory):
    h = hashlib.sha256()
    for k,x in sorted(memory.state_dict().items()):
        h.update(k.encode())
        h.update(str((tuple(x.shape),str(x.dtype))).encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    h.update(str(memory.c).encode())
    return h.hexdigest()


def read(path,model):
    with safe_open(path,framework="pt") as f:
        if f.metadata() or f.keys()!=["state"]:
            raise ValueError("unreported channel")
        state = f.get_tensor("state")
    c = model.c
    if (state.ndim!=3 or state.shape[1:]!=(c.slots,c.row) or state.dtype!=torch.float32
            or len(state)%2 or not torch.isfinite(state).all()):
        raise ValueError("wrong memory size, precision or values")
    seen = state[:,:,-1]
    if ((seen!=0)&(seen!=1)).any() or (seen[:,:-1]>seen[:,1:]).any():
        raise ValueError("noncanonical occupancy")
    if state[seen==0].any() or (state[:,:,-2]<0).any():
        raise ValueError("nonempty unused slots or negative age")
    return state


def tick(memory,state,items,featurize):
    """Only items at the current tick, never a future question or target."""
    idx = []
    lines = []
    seconds = []
    for i,event in enumerate(items):
        if event is None:
            continue
        if not isinstance(event,(tuple,list)) or len(event)!=2:
            raise ValueError("unexpected supervision field")
        text,dt = event
        if not isinstance(text,str) or not text or type(dt) not in (int,float) or not math.isfinite(dt) or dt<0:
            raise ValueError("invalid input")
        idx.append(i)
        lines.append(text)
        seconds.append(dt)
    if not idx:
        return state,0
    pool = sorted(set(lines))
    index = {s:i for i,s in enumerate(pool)}
    features = featurize(pool)
    tokens = features[[index[line] for line in lines]]
    new = memory.observe(state[idx],tokens,torch.tensor(seconds,device=state.device))
    return state.index_copy(0,torch.tensor(idx,device=state.device),new),len(pool)


@torch.no_grad()
def run(args):
    if args.output.exists():
        raise FileExistsError("retain old memory")
    processor,model,base = load(args.model,threads=args.threads)
    reset(model)
    pipe = Passage(model,processor.tokenizer)
    collector = Survey(base["width"],pipe.scale).requires_grad_(False).eval()
    resolver,spec = load_model(args.resolver,base["revision"])
    mem = resolver.memory
    buf = json.loads(args.arrivals.read_text())
    if not buf or not all(isinstance(seq,list) and 0<len(seq)<=mem.c.slots for seq in buf):
        raise ValueError("invalid episode or overflow")
    state = mem.empty(len(buf))
    calls = []
    begin = time.perf_counter()
    def encode(lines):
        return batches(pipe,collector,lines,args.batch)
    for step in range(max(map(len,buf))):
        reset(model)
        items = [group[step] if step<len(group) else None for group in buf]
        state,n = tick(mem,state,items,encode)
        del items
        calls.append(dict(tick=step+1,distinct=n,seconds=round(time.perf_counter()-begin,3)))
        print(calls[-1],file=sys.stderr,flush=True)
    if not torch.isfinite(state).all():
        raise ValueError("nonfinite carry")
    save_file({"state":state.contiguous()},str(args.output))
    return dict(source=file_id(__file__),encoder=spec["sources"]["semantic.py"],base=base,
                resolver=file_id(args.resolver),basis=memory_id(mem),arrivals=file_id(args.arrivals),
                memory=file_id(args.output),shape=list(state.shape),bytes_per_history=mem.c.bytes,
                stored_bytes=args.output.stat().st_size,ticks=calls,received=sum(map(len,buf)),resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model")
    cli.add_argument("resolver",type=Path)
    cli.add_argument("arrivals",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--batch",type=int,default=8)
    cli.add_argument("--threads",type=int,default=3)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
