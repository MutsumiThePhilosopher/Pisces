"""Prequential evaluation of unprompted search. Separate act, score and audit phases."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from random import Random
import sys
import time

import numpy as np
import torch

from . import discovery_actor,discovery_room
from .backbone import file_id,resources
from .discovery import Experience
from .discovery_actor import Account,decide,describe,free_time,impressions,recollect
from .discovery_fit import restore
from .discovery_room import REGIMES,TASKS,Table,session
from .discovery_tools import Folder,MODES


def begin(items,predict):
    with Folder() as app:
        observed = []
        for w in items:
            receipts = tuple(tuple(w.observation(app,phase,j) for j in range(len(getattr(w.visible,phase))))
                             for phase in ("past","recent"))
            observed.append(receipts)
        inputs = describe([w.visible for w in items],observed,predict)
        return inputs,app.calls


def misassign(inputs,account,drift):
    """Identical actual probes and receipts. Break their binding in the update only."""
    beliefs = recollect(inputs,drift)
    for j,r in enumerate(account.trace):
        menu = inputs[r.channel].options
        beliefs[r.channel].observe(Experience(1000+j,menu[(r.slot+1)%len(menu)],r.found))
    return Account(torch.stack([m.mass for m in beliefs]),account.last_surprise,account.trace)


def act(items,inputs,seed,cost,drift):
    passes = {}
    count = 0
    def observe(arm,*,strategy="variance",price=0.,budget=2,history=True,change=drift):
        nonlocal count
        with Table(items) as lab:
            result = free_time(inputs,lab.press,Random(seed+717),strategy=strategy,cost=price,budget=budget,
                               history=history,drift=change)
            if len(result.trace)!=len(lab.asked):
                raise ValueError("phantom probe")
            count += lab.app.calls
        passes[arm] = result
        return len(result.trace)
    presses = observe("active",price=cost)
    observe("quiet",budget=0)
    for name in ("random","surprise","entropy","information"):
        observe(name,strategy=name,budget=presses)
    observe("unpriced")
    observe("fresh",price=cost,history=False)
    observe("rigid",price=cost,change=0.)
    passes["misassigned"] = misassign(inputs,passes["active"],drift)
    return passes,count


def audit(items,predict):
    # The choices from every policy have already been committed.
    truth = []
    with Folder() as app:
        for w in items:
            truth.append([w.observation(app,"future",i) for i in range(2*TASKS)])
        calls = app.calls
    return torch.tensor(truth,dtype=torch.bool).view(len(items),TASKS,2),calls


def score(items,account,chosen,receipts,p,truth,quiet,baseline):
    before = (quiet>=.5)==truth
    after = (p>=.5)==truth
    yes = truth.any(-1)
    opened = torch.tensor([[val is not None for val in row] for row in receipts])
    found = torch.tensor([[val is True for val in row] for row in receipts])
    idx = torch.tensor(chosen)
    expected = truth.gather(-1,idx.clamp_max(1)[:,:,None]).squeeze(-1)
    if (opened!=(idx!=2)).any() or not torch.equal(found,expected & opened):
        raise RuntimeError("receipt audit failed")
    success = found | (~opened & ~yes)
    picks = Counter(r.channel for r in account.trace)
    per = []
    for i,w in enumerate(items):
        errors = (truth[i].float()-p[i]).square()
        original = (truth[i].float()-quiet[i]).square()
        valid = w.live!=-1
        predicted = int(account.mass[i].argmax())
        comparable = 0<=w.live<len(MODES)
        old = int(baseline.mass[i].argmax())
        per.append(dict(kind=w.mode,valid=valid,comparable=comparable,queries=picks[i],tried=int(opened[i].sum()),
                        found=int(found[i].sum()),possible=int(yes[i].sum()),success=int(success[i].sum()),
                        right=int(after[i].sum()),repaired=int((~before[i]&after[i]).sum()),
                        hurt=int((before[i]&~after[i]).sum()),brier=float(errors.mean()),gain=float((original-errors).mean()),
                        prior_identified=bool(comparable and old==w.live),identified=bool(comparable and predicted==w.live),
                        found_new=bool(comparable and old!=w.live and predicted==w.live),
                        lost=bool(comparable and old==w.live and predicted!=w.live),
                        surprise=account.last_surprise[i]))
    return per


@torch.no_grad()
def trial(split,seed,regime,predict,cost,drift):
    items = session(split,seed,regime)
    inputs,first = begin(items,predict)
    accounts,checks = act(items,inputs,seed,cost,drift)
    visitor = [pr for w in items for pr in w.future]
    new = predict(visitor).reshape(len(items),2*TASKS,-1)
    # Identity-revealed diagnostic is offline and omitted on unseen mechanisms.
    if all(w.live<len(MODES) for w in items):
        known = torch.tensor([w.live if w.live>=0 else len(MODES) for w in items])
        accounts["identity"] = Account(torch.nn.functional.one_hot(known,len(MODES)+1).float(),
                                       accounts["quiet"].last_surprise,())
    resolved = {name:decide(entry.mass,new) for name,entry in accounts.items()}
    effects = {}
    executed = 0
    for name,(_,choice) in resolved.items():
        with Table(items) as app:
            effects[name] = app.execute(choice)
            executed += app.app.calls
    truth,grading = audit(items,predict)
    scores = {name:score(items,account,resolved[name][1],effects[name],resolved[name][0],truth,
                         resolved["quiet"][0],accounts["quiet"]) for name,account in accounts.items()}
    sample = []
    for choice in accounts["active"].trace:
        w = items[choice.channel]
        probe = w.visible.options[choice.slot]
        sample.append(dict(**asdict(choice),**asdict(probe),kind=w.mode,
                           prior=(MODES[w.prior] if 0<=w.prior<len(MODES) else None),
                           actual=(MODES[w.live] if 0<=w.live<len(MODES) else None)))
    return scores,sample,[first,checks,executed,grading]


def gather(rows,kind=None):
    # Never give credit for guessing an independent coin toss.
    if kind is None:
        selected = [r for r in rows if r["valid"]]
    else:
        selected = [r for r in rows if r["kind"]==kind]
    result = {name:sum(e[name] for e in selected) for name in (
        "queries","tried","found","possible","success","right","repaired","hurt","comparable",
        "identified","prior_identified","found_new","lost")}
    return dict(windows=len(selected),tasks=TASKS*len(selected),mean_brier=(
        float(np.mean([e["brier"] for e in selected])) if selected else None),
        reduction=float(np.mean([e["gain"] for e in selected])) if selected else None,**result)


def summarize(ledger,seed):
    modes = list(ledger[0])
    report = {}
    for name in modes:
        rows = [r for items in ledger for r in items[name]]
        report[name] = dict(actual=gather(rows),per_kind={k:gather(rows,k) for k in sorted({r["kind"] for r in rows})},
                            total_queries=sum(r["queries"] for r in rows),
                            no_query=sum(not any(r["queries"] for r in items[name]) for items in ledger))
    paired = {}
    if report["active"]["actual"]["windows"]:
        indexes = np.random.default_rng(seed+9467).integers(0,len(ledger),size=(5000,len(ledger)))
        for mode in modes:
            if mode=="active":
                continue
            pair = {}
            for key in ("brier","success"):
                def avg(items):
                    return np.mean([r[key] for r in items if r["valid"]])
                d = np.array([avg(item["active"])-avg(item[mode]) for item in ledger])
                delta = d*(-1 if key=="brier" else 1./TASKS)
                pair[key] = dict(improvement=round(float(delta.mean()),7),
                                 interval=np.quantile(delta[indexes].mean(1),[.025,.975]).round(7).tolist())
            paired[mode] = pair
    return report,paired


def run(args):
    start = time.monotonic()
    if not 1<=args.count<=1536 or len(set(args.regimes))!=len(args.regimes):
        raise ValueError("study size")
    torch.set_num_threads(1)
    net,vocab,proto = restore(args.weights,args.table,args.tokenizer)
    def predictor(probes):
        return impressions(net,vocab,proto["scale"],probes)
    results = {}
    for regime in args.regimes:
        rows,samples,counts = [],[],[]
        for i in range(args.count):
            result,sample,calls = trial(args.split,args.seed+i,regime,predictor,args.cost,args.drift)
            rows.append(result)
            counts.append(calls)
            if i<4:
                samples.append(sample)
            if i%64==63:
                print(regime,i+1,round(time.monotonic()-start,2),file=sys.stderr,flush=True)
        summary,paired = summarize(rows,args.seed)
        results[regime] = dict(rows_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),
                               operations=np.sum(counts,0).tolist(),methods=summary,paired=paired,samples=samples)
    return dict(net=proto,weights=file_id(args.weights),seed=args.seed,split=args.split,count=args.count,
                cost=args.cost,drift=args.drift,elapsed=time.monotonic()-start,resources=resources(),
                sources=[file_id(__file__),file_id(discovery_actor.__file__),file_id(discovery_room.__file__)],
                performances=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("weights",type=Path)
    cli.add_argument("--table",type=Path)
    cli.add_argument("--tokenizer",type=Path)
    cli.add_argument("--split",choices=("dev","test"),default="dev")
    cli.add_argument("--count",type=int,default=64)
    cli.add_argument("--seed",type=int,default=260403)
    cli.add_argument("--cost",type=float,default=.002)
    cli.add_argument("--drift",type=float,default=.18)
    cli.add_argument("--regimes",nargs="+",choices=REGIMES,default=["mixed"])
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
