"""Read a whole anonymous text OR take later queries. No syntax tools here."""
import argparse
import json
from pathlib import Path
import time

from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch

from . import code_memory
from .backbone import file_id,resources
from .code_memory import Notebook,encode,features,pieces,quantize,unpack


def restore(path):
    with safe_open(path,framework="pt") as reader:
        meta = json.loads(reader.metadata()["protocol"])
    if meta["reader"]!=file_id(code_memory.__file__):
        raise ValueError("incompatible reader")
    net = Notebook()
    net.load_state_dict(load_file(path),strict=True)
    return net.requires_grad_(False).eval()


def write(net,source,width,salt,condition):
    parts = pieces(source)
    if condition=="scramble":
        # Position is deliberately lost, while every original piece is retained.
        rng = torch.Generator().manual_seed(59419)
        order = torch.randperm(len(parts),generator=rng)
        parts = [parts[k] for k in order.tolist()]
    x = features(parts)
    keys = encode(parts,width,salt)
    valid = torch.ones(1,len(parts),dtype=torch.bool)
    if condition=="bag":
        value = keys.mean(0)
        return torch.outer(value,value)[None]
    if condition=="no_timing":
        # Equalize the learned gates at the same total activation.
        a,b = net.gates(x[None],valid)
        h = code_memory.inclusive(keys[None],torch.full_like(a,float(a.mean())))
        return torch.bmm(h.transpose(1,2),keys[None]*b.mean())
    if condition not in ("main","scramble"):
        raise ValueError("unknown intervention")
    return net.impression(keys[None],x[None],valid)


def open_matrix(path,width):
    with safe_open(path,framework="pt") as reader:
        if reader.metadata() or set(reader.keys())!={"step","matrix"}:
            raise ValueError("unreported memory channel")
        blob = reader.get_tensor("matrix")
        step = reader.get_tensor("step")
    if blob.ndim!=3 or blob.shape[1:]!=(width,width):
        raise ValueError("matrix width")
    return unpack(blob,step)


def later(net,matrix,prompts,salt,control):
    if control=="empty":
        matrix = torch.zeros_like(matrix)
    elif control=="other":
        if len(matrix)<2:
            raise ValueError("another program required")
        matrix = matrix.roll(1,0)
    elif control!="same":
        raise ValueError("bad memory substitution")
    results = []
    for memory,queries in zip(matrix,prompts,strict=True):
        if not queries or not all(type(row) is list and len(row)==3 and len(set(row))==3 and
                                  all(isinstance(label,str) and label.isidentifier() for label in row)
                                  for row in queries):
            raise ValueError("which of two locations")
        keys = encode([x for row in queries for x in row],matrix.size(1),salt)
        q = keys.reshape(1,len(queries),3,-1)
        score = net.project(memory[None],q)[0]
        results.append(score.softmax(1)[:,1])
    return torch.cat(results)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    if args.output.exists():
        raise ValueError("preserve prior run")
    network = restore(args.network)
    rows = json.loads(args.current.read_bytes())
    if not isinstance(rows,list) or not rows:
        raise ValueError("anonymous batches required")
    ready = time.monotonic()
    if args.phase=="read" and not args.memory:
        if not all(isinstance(row,str) and 0<len(row.encode())<=36000 for row in rows):
            raise ValueError("bounded raw text only")
        states = [write(network,s,args.width,args.salt,args.condition) for s in rows]
        values,step = quantize(torch.cat(states))
        fields = {"matrix":values,"step":step}
    elif args.phase=="later" and args.memory and args.condition=="main":
        prior = open_matrix(args.memory,args.width)
        fields = {c:later(network,prior,rows,args.salt,c) for c in ("same","other","empty")}
    else:
        raise ValueError("unexpected input")
    if not all(torch.isfinite(x).all() for x in fields.values()):
        raise ValueError("nonfinite record")
    save_file(fields,args.output)
    return dict(phase=args.phase,source=file_id(__file__),reader=file_id(code_memory.__file__),
                network=file_id(args.network),current=file_id(args.current),output=file_id(args.output),n=len(rows),
                prior=file_id(args.memory) if args.memory else None,condition=args.condition,
                salt=args.salt,width=args.width,bytes=args.width**2+4,file_bytes=args.output.stat().st_size,
                initialization=ready-start,elapsed=time.monotonic()-ready,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase",choices=("read","later"))
    for key in ("network","current","output"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--width",type=int,default=64)
    cli.add_argument("--salt",type=int,default=37039)
    cli.add_argument("--condition",choices=("main","no_timing","bag","scramble"),default="main")
    cli.add_argument("--memory",type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
