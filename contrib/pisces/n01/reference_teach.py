"""Measure one recurrent core and a frozen semantic reader. Artificial data only."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
from time import perf_counter
import zlib

import torch

from . import reference,reference_course,world
from .backbone import file_id,load,resources


def mark(stage,**fields):
    print(json.dumps(dict(stage=stage,**fields),allow_nan=False,separators=(",",":")),flush=True)


def checksum(items):
    return hashlib.sha256("".join(q.key() for q in items).encode()).hexdigest()


def pack(rows):
    """Quantized priors, coverage and top-token flags. No words, outcomes or labels."""
    arr = bytearray()
    for row in rows:
        p = row["scores"]
        if not 2<=len(p)<=13 or any(not 0<=v<=1 for v in p) or abs(sum(p)-1)>1.e-4:
            raise ValueError("invalid reader output")
        arr.extend([round(255*v) for v in p])
        arr.extend((round(row["mass"]*255),int(row["outside"])))
    return zlib.compress(bytes(arr),9)


def unpack(raw,items):
    n = sum(len(item.candidates)+3 for item in items)
    reader = zlib.decompressobj()
    data = reader.decompress(raw,n+1)
    if not reader.eof or reader.unused_data or len(data)!=n:
        raise ValueError("wrong distribution length")
    results = []
    cursor = 0
    for item in items:
        width = len(item.candidates)+1
        scores = data[cursor:cursor+width]
        cursor += width
        mass,other = data[cursor:cursor+2]
        if abs(sum(scores)-255)>width/2+.01 or other>1:
            raise ValueError("bad probability sum")
        results.append(dict(scores=[v/sum(scores) for v in scores],mass=mass/255,outside=bool(other)))
        cursor += 2
    return results


def measure(device,width,slots,batch,span):
    """The same recurrent update as used by the actor, measured without a language model resident."""
    torch.manual_seed(71193)
    if device=="cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    spec = world.Spec(width=width,slots=slots,neighbors=4,memory=64)
    core = world.World(spec).to(device)
    opt = torch.optim.AdamW(core.parameters(),lr=.00035)
    views = torch.rand(span+1,batch,160,26,device=device)
    actions = torch.rand(span,batch,7,device=device)
    observed = torch.rand(span,batch,160,6,device=device)
    weight = torch.rand_like(observed)
    horizon = torch.full((batch,),.10,device=device)
    start = perf_counter()
    losses = []
    for _ in range(4):
        state = core.begin(views[0])
        total = 0
        for t in range(span):
            p = core.forecast(state,actions[t],horizon)
            state,outcome = core.learn(state,p,observed[t],weight[t],views[t+1],horizon)
            total = total-outcome.score.mean()/span
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(),max_norm=1,error_if_nonfinite=True)
        opt.step()
        losses.append(round(total.detach().item(),5))
    seconds = perf_counter()-start
    peak = torch.cuda.max_memory_allocated() if device=="cuda" else None
    numel = sum(x.numel() for x in core.parameters())
    with torch.no_grad():
        single = core.begin(views[0,:1])
        def synchronize():
            if device=="cuda":
                torch.cuda.synchronize()
        synchronize()
        elapsed = []
        for k in range(42):
            i = k%span
            t = perf_counter()
            future = core.forecast(single,actions[i,:1],horizon[:1])
            single,_ = core.learn(single,future,observed[i,:1],weight[i,:1],views[i+1,:1],horizon[:1])
            synchronize()
            if k>=10:
                elapsed.append(1000*(perf_counter()-t))
    lat = sorted(elapsed)
    return dict(steps=span,updates=4,parameters=numel,peak=peak,batch=batch,train_s=seconds,
                recurrent_ms=[round(lat[16],3),round(lat[30],3)],synthetic_loss=losses,
                width=width,slots=slots,source=file_id(world.__file__))


def teach(path,device,batch):
    if device=="cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    teacher,model,spec = load(path,device=device,threads=2)
    items = reference_course.material()
    if len(set(items))!=len(items):
        raise ValueError("duplicate evaluation")
    mark("reader",model=spec["model"],revision=spec["revision"],parameters=spec["model_parameters"],
         count=len(items),items=checksum(items),program=file_id(reference.__file__))
    def notify(calls,n,elapsed):
        if calls==1 or calls%48==0 or n==len(items):
            mark("queries",calls=calls,n=n,seconds=elapsed)
    values = reference.interpret(teacher,model,items,batch,notify)
    rows = values.pop("responses")
    packed = pack(rows)
    if len(unpack(packed,items))!=len(items):
        raise ValueError("incomplete")
    if len(packed)>24000:
        raise ValueError("oversized prior table")
    part = 2400
    for i in range(0,len(packed),part):
        mark("probabilities",part=i//part,code=base64.b64encode(packed[i:i+part]).decode())
    mark("lessons",digest=hashlib.sha256(packed).hexdigest(),length=len(packed),
         count=len(items),items=checksum(items),**values,
         peak=torch.cuda.max_memory_allocated() if device=="cuda" else None,
         process=resources())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--batch",type=int,default=16)
    args = p.parse_args()
    torch.set_num_threads(2)
    for width,slots in ((32,6),(256,32)):
        mark("capacity",**measure(args.device,width,slots,4,8))
    mark("complete")
    teach(args.model,args.device,args.batch)
