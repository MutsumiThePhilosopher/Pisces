"""Collect operating measurements. Models do not receive the experimental load."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from . import pace_work,pace_room
from .backbone import file_id,resources
from .pace_room import examples,sharing,sequence
from .pace_work import Archive,new_actor,perform


BATCHES = (1,2,4,8,16,32)
SPANS = (1000/60,1000/40,1000/30)


def gauge(entry):
    v = [math.log1p(entry[k]) for k in ("ms","cpu","wait","slices")]
    return v+[1.-entry["cpu"]/max(.001,entry["ms"])]


def describe(batch):
    if len(batch) not in BATCHES:
        raise ValueError("invalid batch")
    lengths = [len(t) for episode in batch for t,_ in episode]
    n = len(batch)
    return [math.log2(n),sum(lengths)/len(lengths)/20,max(lengths)/32,
            math.log1p(len({ch for row in batch for t,_ in row for ch in t}))]


def signal(traces,batch):
    if len(traces)!=3:
        raise ValueError("three prior foreground receipts required")
    return describe(batch)+[value for row in traces for value in gauge(row)]


def observation(paths):
    return dict(source=file_id(__file__),work=file_id(pace_work.__file__),world=file_id(pace_room.__file__),
                models=[file_id(p) for p in paths],batches=list(BATCHES),deadline_ms=list(SPANS))


def workspace(root,name,contract):
    directory = Path(root)/name
    directory.mkdir(mode=0o700)
    return Archive(directory,contract)


def warm(stream,foreground,background):
    history = deque(maxlen=3)
    for i in range(6):
        rows = examples("fit",33241+i,9)
        history.append(perform(stream,foreground,rows[:1],audit=True))
        perform(stream,background,rows[1:],audit=True)
    return history


def run(args):
    if not 64<=args.count<=16384:
        raise ValueError("bounded collection")
    start = monotonic()
    rng = Random(args.seed+321)
    rows = []
    with sharing(args.paths,1200) as pressure,TemporaryDirectory() as root:
        stream,contract = new_actor(args.paths)
        front = workspace(root,"front",contract)
        back = workspace(root,"archive",contract)
        pressure.set(0)
        history = warm(stream,front,back)
        order = []
        for j,load in enumerate(sequence(args.count,args.seed)):
            if not order:
                order = rng.sample(BATCHES,len(BATCHES))
            n = order.pop()
            items = examples("fit",args.seed+j,1+max(BATCHES))
            # In a fraction of transitions another task appears or leaves
            # after the foreground operation, before the archive can react.
            late = rng.random()<.18
            if not late:
                pressure.set(load)
            entry = perform(stream,front,items[:1],audit=True)
            history.append(entry)
            planned = signal(history,items[1:1+n])
            if late:
                pressure.set(load)
            outcome = perform(stream,back,items[1:1+n],audit=True)
            rows.append(dict(id=j,x=planned,y=outcome,condition=load,foreground=entry))
            if (j+1)%256==0:
                print(j+1,round(monotonic()-start,2),file=sys.stderr,flush=True)
    return dict(study=observation(args.paths),contract=contract,seed=args.seed,split="fit",
                n=len(rows),rows=rows,restored=front.version+back.version,
                foreground_work=pressure.work,elapsed=monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("paths",type=Path,nargs=5)
    cli.add_argument("--count",type=int,default=4608)
    cli.add_argument("--seed",type=int,default=731291)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
