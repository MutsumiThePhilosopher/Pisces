"""Prospective check of a second inquiry. One real answer per permitted test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
import time

import numpy as np
import torch

from . import follow,follow_fit,investigation
from .backbone import file_id,resources
from .discovery_actor import decide
from .discovery_room import Table,window
from .discovery_study import audit
from .discovery_tools import Folder
from .follow_fit import enter,signature


COST = .05


def result(probs,actions,receipts,truth,initial):
    good = truth.any(-1)
    found = tried = missed = deferred = 0
    for j,(which,received) in enumerate(zip(actions,receipts,strict=True)):
        if which==2:
            if received is not None:
                raise ValueError("nonexistent receipt")
            missed += int(good[j])
            deferred += int(not good[j])
        else:
            if type(received) is not bool or received!=bool(truth[j,which]):
                raise ValueError("mismatched search receipt")
            tried += 1
            found += int(received)
    correct = ((probs>=.5)==truth)
    return dict(success=found+deferred,found=found,attempts=tried,failed=tried-found,
                deferred=deferred,missed=missed,fix=int((correct&~initial).sum()),
                hurt=int((~correct&initial).sum()),brier=float((probs-truth.float()).square().mean()))


@torch.inference_mode()
def evaluate(item,seed,predict,model):
    case = enter(item,predict,seed)
    if case is None:
        return None
    probe = case.first.request
    old = {q.target for q in item.visible.past+item.visible.recent}
    if probe.target in old:
        raise ValueError("a repeated test")
    with Folder() as app:
        first = app.contains(probe,item.live)
    active = follow.signals(case,first)
    proposed,peak = follow.propose(model,active,seed,COST)
    # Seal every second-action choice, including deliberate stops, before
    # the first of these new probes can reach an actual search implementation.
    names = {key:None if index is None else vars(active.probes[index]) for key,index in proposed.items()}
    record = dict(one=vars(probe),seen=first,proposals=names,peak=peak)
    stamp = sha256(json.dumps(record,sort_keys=True,allow_nan=False).encode()).hexdigest()
    unique = sorted({j for j in proposed.values() if j is not None})
    obtained = {None:None}
    for index in unique:
        choice = active.probes[index]
        if choice.target in old or choice.target==probe.target:
            raise ValueError("opportunity to count one receipt twice")
        with Folder() as app:
            obtained[index] = app.contains(choice,item.live)
    masses = {"quiet":case.belief.prior,"once":active.current}
    for arm,index in proposed.items():
        masses[arm] = active.conclude(index,obtained[index])
    # No future task text is passed to perception until all tests are closed.
    future = predict(list(item.future))[None]
    choices = {k:decide(m[None],future) for k,m in masses.items()}
    receipts = {}
    for name,(_,pressed) in choices.items():
        with Table([item]) as table:
            receipts[name] = table.execute(pressed)[0]
    actual,calls = audit([item],predict)
    initial = ((choices["once"][0][0]>=.5)==actual[0])
    totals = {}
    for name,(estimate,actions) in choices.items():
        index = proposed.get(name)
        second = int(index is not None)
        coincident = second and active.probes[index] in item.future
        totals[name] = dict(second=second,checks=second+int(name!="quiet"),
                            overlap=int(coincident),identified=int(masses[name].argmax())==item.live,
                            **result(estimate[0],actions[0],receipts[name],actual[0],initial))
    return dict(kind=item.mode,seed=seed,n=len(active.probes),peak=peak,stamp=stamp,
                unique_seconds=len(unique),verification_calls=calls,arms=totals)


def interval(values,draw):
    return dict(mean=float(values.mean()),ci=np.quantile(values[draw].mean(1),[.025,.975]).tolist(),
                win=int((values>0).sum()),loss=int((values<0).sum()))


def aggregate(rows,total):
    if not rows:
        return dict(n=0)
    n = len(rows)
    eligible = [j for j,row in enumerate(rows) if row["n"]>0]
    Random(764570).shuffle(eligible)
    count = sum(row["arms"]["selective"]["second"] for row in rows)
    first = set(eligible[:count])
    records = []
    for i,row in enumerate(rows):
        summary = dict(row["arms"])
        for key,arm in (("equal","random"),("equal_value","learned")):
            summary[key] = summary[arm if i in first else "once"]
        summary["local_random"] = summary["random" if summary["selective"]["second"] else "once"]
        records.append(summary)
    by_method = {}
    vectors = {}
    for arm in records[0]:
        v = {k:np.array([item[arm][k] for item in records],dtype=np.float64) for k in records[0][arm]}
        out = {key:int(x.sum()) if key!="brier" else float(x.mean()) for key,x in v.items()}
        # Comparing against no inquiry counts the cost of the first one as well.
        v["net"] = v["success"]-COST*v["checks"]
        out["net"] = float(v["net"].sum())
        by_method[arm] = out
        vectors[arm] = v
    if any(by_method[k]["second"]!=count for k in ("equal","equal_value","local_random")):
        raise ValueError("unmatched additional costs")
    take = np.random.default_rng(73515).integers(0,n,size=(5000,n))
    main = vectors["selective"]
    paired = {}
    for name,v in vectors.items():
        if name=="selective":
            continue
        diff = {field:interval(main[field]-v[field],take) for field in ("success","found","brier","net")}
        diff["amortized"] = diff["net"]["mean"]*n/total
        diff["prices"] = {str(c):float((main["success"]-v["success"]-
                                         c*(main["checks"]-v["checks"])).mean()) for c in (0.,.01,.10,.20)}
        paired[name] = diff
    activity = {}
    for kind in sorted({r["kind"] for r in rows}):
        subset = [r for r in rows if r["kind"]==kind]
        gain = [r["arms"]["selective"]["success"]-r["arms"]["once"]["success"] for r in subset]
        activity[kind] = dict(n=len(subset),better=sum(v>0 for v in gain),worse=sum(v<0 for v in gain),
                              improvement=sum(gain),extra=sum(r["arms"]["selective"]["second"] for r in subset))
    return dict(n=n,eligible=len(eligible),rate=n/total,methods=by_method,paired=paired,activity=activity,
                experiments=n+sum(row["unique_seconds"] for row in rows),
                verification=sum(row["verification_calls"] for row in rows))


def run(args):
    if not 1<=args.count<=8192:
        raise ValueError("bounded study")
    torch.set_num_threads(1)
    start = time.monotonic()
    predict = follow_fit.surface(args.model)
    model = follow_fit.load(args.value,args.model)
    rows = []
    for j in range(args.count):
        seed = args.seed+j
        item = (window(args.split,Random(seed),"transfer") if args.transfer
                else investigation.face(seed,args.split))
        value = evaluate(item,seed,predict,model)
        if value is not None:
            rows.append(value)
        if (j+1)%512==0:
            print(j+1,len(rows),round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    return dict(protocol=signature(args.model),program=file_id(__file__),value=file_id(args.value),
                seed=args.seed,split=args.split,transfer=args.transfer,windows=args.count,
                prior_cost=16*args.count,price=COST,summary=aggregate(rows,args.count),records=rows,
                elapsed=time.monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("value",type=Path)
    cli.add_argument("--count",type=int,default=768)
    cli.add_argument("--seed",type=int,default=3471561)
    cli.add_argument("--transfer",action="store_true")
    cli.add_argument("--split",choices=("dev","test"),default="dev")
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
