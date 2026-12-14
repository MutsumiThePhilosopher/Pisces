"""Compare precommitted decisions using measurements of actual foreground and archive work."""
import argparse
from collections import deque
from dataclasses import asdict
import json
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from . import pace,pace_fit
from .backbone import file_id,resources
from .pace import COST,Proposal
from .pace_data import BATCHES,SPANS,observation,warm,workspace
from .pace_room import examples,sharing,sequence
from .pace_work import new_actor,perform


def bids(models,setup,trace,earlier,items,deadline):
    # Exactly the same tasks and recent measurements, before any submission.
    return dict(current=pace.decide(models[0],trace,items,deadline),
                blind=pace.decide(models[1],trace,items,deadline),
                older=pace.decide(models[0],earlier,items,deadline),
                recent=pace.simple(trace,setup["cpu"],deadline),
                fixed=Proposal(setup["fixed"][str(deadline)],0.),
                eight=Proposal(8,0.),maximum=Proposal(BATCHES[-1],0.),pause=Proposal(0,0.))


def evaluate(proposal,deadline,costs):
    n = proposal.count
    duration = proposal.overhead_ms
    if n:
        receipt = costs[n]
        if receipt["count"]!=n or not receipt["accepted"]:
            raise ValueError("unmatched submitted work")
        duration += receipt["ms"]
    over = duration>deadline
    done = n if not over else 0
    return dict(size=n,late=over,delivered=done,value=done-COST*int(over),idle=n==0,
                elapsed=duration,overhead=proposal.overhead_ms)


def estimate(proposal,deadline,costs):
    if not proposal.chance:
        return None
    if not (len(proposal.chance)==len(proposal.median_ms)==len(proposal.work_ms)==len(BATCHES)):
        raise ValueError("incomplete prediction")
    # Fixed service times without the separate decision cost for timing error.
    # Compare probability on the available budget, including the decision time.
    brier = []
    wall = []
    cpu = []
    bias = []
    for i,count in enumerate(BATCHES):
        measured = costs[count]
        on_time = float(measured["ms"]+proposal.overhead_ms<=deadline)
        brier.append((proposal.chance[i]-on_time)**2)
        bias.append(proposal.chance[i]-on_time)
        wall.append(abs(proposal.median_ms[i]-measured["ms"]))
        cpu.append(abs(proposal.work_ms[i]-measured["cpu"]))
    return dict(brier=sum(brier)/len(brier),wall=sum(wall)/len(wall),
                cpu=sum(cpu)/len(cpu),bias=sum(bias)/len(bias))


def paired(x,sample):
    grouped = x.reshape(sample.shape[1],-1).mean(1)
    return dict(delta=float(x.mean()),ci=np.quantile(grouped[sample].mean(1),[.025,.975]).tolist())


def summarize(rows):
    if len(rows)<24 or len(rows)%24:
        raise ValueError("test requires full intervals")
    cols = {}
    means = {}
    for name in rows[0]["decisions"]:
        arm = [r["decisions"][name] for r in rows]
        cols[name] = v = {k:np.array([row[k] for row in arm],dtype=np.float64) for k in arm[0]}
        means[name] = dict(value=float(v["value"].mean()),delivered=int(v["delivered"].sum()),
                           idle=int(v["idle"].sum()),late=int(v["late"].sum()),
                           submitted=int(v["size"].sum()),avg_ms=float(v["elapsed"].mean()),
                           p95_ms=float(np.quantile(v["elapsed"],.95)),
                           overhead_ms=float(v["overhead"].mean()))
        if name in rows[0]["forecast"]:
            for field in rows[0]["forecast"][name]:
                values = np.array([r["forecast"][name][field] for r in rows])
                v[field] = values
                means[name][field] = float(values.mean())
    m = len(rows)//24
    sample = np.random.default_rng(42782).integers(0,m,size=(5000,m))
    main = cols["current"]
    differences = {}
    for label,v in cols.items():
        if label=="current":
            continue
        differences[label] = {k:paired(main[k]-v[k],sample) for k in
                              ("value","late","delivered","wall","cpu","brier") if k in v}
        differences[label]["prices"] = {str(c):float((main["delivered"]-v["delivered"]-
                                          c*(main["late"]-v["late"])).mean()) for c in (0,4,32)}
    loads = {}
    for condition in sorted({r["load"] for r in rows}):
        where = np.array([r["load"]==condition for r in rows])
        loads[condition] = dict(n=int(where.sum()),median_front=float(np.median(
            [r["front"]["ms"] for r in rows if r["load"]==condition])),
            avg_selected={k:float(v["size"][where].mean()) for k,v in cols.items()},
            avg_return={k:float(v["value"][where].mean()) for k,v in cols.items()},
            miss={k:int(v["late"][where].sum()) for k,v in cols.items()})
    return dict(n=len(rows),metrics=means,paired=differences,by_load=loads)


def run(args):
    if not 24<=args.count<=2040 or args.count%24:
        raise ValueError("bounded test with complete clusters")
    start = monotonic()
    rng = Random(args.seed+735)
    settings = (0,1,2) if args.transfer else (0,2)
    models,setup = pace_fit.load(args.weights,args.paths)
    data = []
    with sharing(args.paths,1200) as pressure,TemporaryDirectory() as root:
        stream,contract = new_actor(args.paths)
        front = workspace(root,"current",contract)
        archives = {k:workspace(root,"archive-"+str(k),contract) for k in BATCHES}
        pressure.set(0)
        history = warm(stream,front,archives[1])
        delayed = deque([tuple(history)]*8,maxlen=8)
        windows = []
        for j,load in enumerate(sequence(args.count,args.seed,settings)):
            if not windows:
                windows = rng.sample(SPANS,len(SPANS))
            deadline = windows.pop()
            items = examples(args.split,args.seed+j,1+max(BATCHES))
            late = rng.random()<.18
            if not late:
                pressure.set(load)
            before = perform(stream,front,items[:1],audit=True)
            history.append(before)
            proposals = bids(models,setup,history,delayed[0],items[1:],deadline)
            delayed.append(tuple(history))
            if late:
                pressure.set(load)
            # Same operation is charged once, even if multiple forecasters
            # had selected it. Task order is independent of all proposals.
            times = {}
            for k in rng.sample(BATCHES,len(BATCHES)):
                times[k] = perform(stream,archives[k],items[1:1+k],audit=True)
            row = {name:evaluate(proposal,deadline,times) for name,proposal in proposals.items()}
            forecasts = {name:estimate(proposal,deadline,times) for name,proposal in proposals.items()
                         if proposal.chance}
            data.append(dict(load=load,after=late,budget=deadline,front=before,costs=times,
                             decisions=row,forecast=forecasts,proposals={k:asdict(v) for k,v in proposals.items()}))
            if (j+1)%48==0:
                print(j+1,round(monotonic()-start,2),file=sys.stderr,flush=True)
        restored = front.version+sum(a.version for a in archives.values())
    return dict(program=file_id(__file__),source=observation(args.paths),weights=file_id(args.weights),
                seed=args.seed,split=args.split,transfer=args.transfer,elapsed=monotonic()-start,
                restored=restored,replay=pressure.work,summary=summarize(data),rows=data,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("paths",type=Path,nargs=5)
    cli.add_argument("weights",type=Path)
    cli.add_argument("--split",choices=("dev","days","rooms"),default="dev")
    cli.add_argument("--seed",type=int,default=38480)
    cli.add_argument("--count",type=int,default=24)
    cli.add_argument("--transfer",action="store_true")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
