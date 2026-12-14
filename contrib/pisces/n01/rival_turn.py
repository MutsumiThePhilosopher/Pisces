"""Anonymous cold writing or later decisions, never both in a single run."""
import argparse
import json
from pathlib import Path
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .backbone import file_id,resources
from .resident import Resident
from .rival_fit import weights
from .rivals import previous
from .texture import WithTexture


def store(agent,source):
    if not source or any(len(items)!=agent.mem.c.slots for items in source):
        raise ValueError("complete episodes only")
    # Encode identical new texts once per tick, independently of queries.
    state = agent.mem.empty(len(source))
    for tick in range(agent.mem.c.slots):
        incoming = [items[tick] for items in source]
        if any(not isinstance(e,list) or len(e)!=2 or type(e[0]) is not str or
               type(e[1]) is not int or not 0<=e[1]<=1.e8 for e in incoming):
            raise ValueError("text and elapsed time only")
        texts = sorted(set(e[0] for e in incoming))
        offsets = {text:k for k,text in enumerate(texts)}
        features = torch.cat([agent.vector(texts[j:j+96]) for j in range(0,len(texts),96)])
        values = features[[offsets[row[0]] for row in incoming]]
        delays = torch.tensor([e[1] for e in incoming],dtype=values.dtype)
        old = agent.mem.age(state,delays)
        record = torch.cat((values,values.new_zeros(len(values),1),values.new_ones(len(values),1)),1)
        state = torch.cat((old[:,1:],record[:,None]),1)
    if not torch.isfinite(state).all():
        raise ValueError("bad impression")
    return state


def restore(path,c,n):
    with safe_open(path,framework="pt") as f:
        if f.metadata() or f.keys()!=["memory"]:
            raise ValueError("unreported recall")
        state = f.get_tensor("memory")
    if (state.shape!=(n,c.slots,c.row) or state.dtype!=torch.float32 or not state.isfinite().all()
            or not (state[:,:,-1]==1).all() or (state[:,:,-2]<0).any()
            or (state[:,1:,-2]>state[:,:-1,-2]).any()):
        raise ValueError("invalid duration or shape")
    return state


def respond(agent,module,state,source,controls=True):
    if (not source or any(type(q) is not list or len(q)!=6 or
                         not all(type(t) is str and t for t in q) for q in source)):
        raise ValueError("later questions only")
    batch = sorted(set(s for block in source for s in block))
    positions = {t:i for i,t in enumerate(batch)}
    encoded = torch.cat([agent.vector(batch[i:i+96],question=True) for i in range(0,len(batch),96)])
    questions = encoded[torch.tensor([[positions[text] for text in block] for block in source])]
    fields = {}
    for j in range(0,len(source),48):
        x,y = state[j:j+48],questions[j:j+48]
        frozen = agent.decoder
        votes = {}
        if module is None:
            votes["base"] = frozen(x,y)
        else:
            votes["new"] = module(frozen,x,y)
            if controls:
                votes["rekey"] = frozen(x,y)
                votes["latest"] = previous(frozen,x,y)
                votes["static"] = module(frozen,x,y,temporal=False)
                votes["independent"] = module(frozen,x,y,similarity=False)
                votes["clear"] = module(frozen,x,y,history=False)
        for method,r in votes.items():
            tensors = dict(vote=r.word.softmax(-1),pages=r.forecast.sigmoid(),
                           action=r.policy.argmax(-1),origin=r.scores.argmax(-1))
            if method in ("base","new"):
                tensors["view"] = r.context
            for label,value in tensors.items():
                fields.setdefault(method+"."+label,[]).append(value)
    return {k:torch.cat(v) for k,v in fields.items()}


@torch.inference_mode()
def run(args):
    t = time.monotonic()
    torch.set_num_threads(1)
    if args.output.exists():
        raise ValueError("new output required")
    agent = Resident(*args.inputs)
    source = json.loads(args.source.read_bytes())
    if not 1<=len(source)<=4096:
        raise ValueError("bounded histories")
    if args.phase=="write" and args.memory is None and args.network is None:
        if args.surface:
            agent = WithTexture(agent,args.surface)
        result = dict(memory=store(agent,source))
    elif args.phase=="read" and args.memory is not None and not args.surface:
        module = None
        if args.network is not None:
            module,info = weights(agent,args.network)
            if info.get("surface"):
                agent = WithTexture(agent,info["surface"])
        state = restore(args.memory,agent.mem.c,len(source))
        result = respond(agent,module,state,source,not args.single)
    else:
        raise ValueError("one role required")
    if not all(x.isfinite().all() for x in result.values()):
        raise ValueError("nonfinite view")
    save_file(result,args.output)
    return dict(phase=args.phase,n=len(source),program=file_id(__file__),inputs=[file_id(f) for f in args.inputs],
                memory=file_id(args.memory) if args.memory else None,bytes=agent.mem.c.bytes,
                material=file_id(args.source),output=file_id(args.output),surface=args.surface,
                network=file_id(args.network) if args.network else None,
                elapsed=time.monotonic()-t,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase",choices=("read","write"))
    cli.add_argument("inputs",nargs=4,type=Path)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--memory",type=Path)
    cli.add_argument("--surface",choices=["surface","short","mixed"])
    cli.add_argument("--network",type=Path)
    cli.add_argument("--single",action="store_true")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
