"""Examine new search proposals against actual files after predictions are sealed."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import own_probe,investigation
from .backbone import file_id,resources
from .discovery_actor import decide,impressions
from .discovery_fit import restore
from .discovery_room import Table
from .discovery_study import audit
from .discovery_tools import Folder
from .own_probe import discrepancy,imagine,rank,revise


def encounter(item,seed,predict):
    history = item.visible.past+item.visible.recent
    p = predict(history)
    with Folder() as app:
        older,now = [tuple(item.observation(app,stage,k) for k in range(len(rows)))
                     for stage,rows in (("past",item.visible.past),("recent",item.visible.recent))]
    problem = discrepancy(older,now,p)
    if problem is None:
        return None
    proposals,n,cert = imagine(history,problem,predict,seed)
    # Only the additional comparison can examine a supplied menu.
    alternatives,_ = rank(problem,item.visible.options,predict,seed+123)
    proposals.update(menu=alternatives["top"],quiet=None)
    considered = {}
    for key,trial in proposals.items():
        if trial is None:
            considered[key] = None
        else:
            considered[key] = [asdict(trial.request),trial.opinions,trial.forecasts.tolist()]
    fixed = hashlib.sha256(json.dumps(considered,sort_keys=True).encode()).hexdigest()
    fresh_names = {x.target for x in history}
    opinions = {}
    for name,trial in proposals.items():
        returned = None
        if trial is not None:
            if name!="menu" and trial.request.target in fresh_names:
                raise ValueError("not a new file")
            with Folder() as app:
                returned = app.contains(trial.request,item.live)
        opinions[name] = revise(problem,trial,returned)

    # Unseen follow-ups only become observable AFTER all choices to check.
    futures = predict(list(item.future))[None]
    choices = {k:decide(m[None],futures) for k,m in opinions.items()}
    receipts = {}
    for name,(_,actions) in choices.items():
        with Table([item]) as desk:
            receipts[name] = desk.execute(actions)[0]
    # This examiner, never the decision maker, can now compare both hypotheses.
    truth,_ = audit([item],predict)
    baseline = choices["quiet"][0]
    initial = (baseline>=.5)==truth
    summary = {}
    for name,trial in proposals.items():
        same = different = verified = copied = False
        if trial is not None:
            with Folder() as app:
                observed = tuple(app.contains(trial.request,k) for k in problem.explanations)
            same = trial.opinions[0]==trial.opinions[1]
            different = observed[0]!=observed[1]
            verified = different and observed==trial.opinions
            copied = trial.request in item.future
        estimate,actions = choices[name]
        success = found = opened = 0
        for j,(selected,value) in enumerate(zip(actions[0],receipts[name],strict=True)):
            if selected==2:
                if value is not None:
                    raise ValueError("spurious read")
                success += int(not truth[0,j].any())
            else:
                if value!=bool(truth[0,j,selected]):
                    raise ValueError("bad read")
                opened += 1
                found += int(value)
                success += int(value)
        after = (estimate>=.5)==truth
        summary[name] = dict(tried=trial is not None,contrast=trial is not None and not same,
                             different=different,verified=verified,coincidence=copied,
                             identified=int(opinions[name].argmax())==item.live,
                             fix=int((after & ~initial).sum()),hurt=int((initial & ~after).sum()),
                             success=success,found=found,opened=opened,future=len(receipts[name]),
                             brier=float((estimate-truth.float()).square().mean()))
    return dict(seed=seed,expected=problem.explanations,within=item.live in problem.explanations,
                kind=item.mode,candidates=n,contrasting=cert,commitment=fixed,summary=summary)


def report(records):
    if not records:
        raise ValueError("no observed discrepancy")
    rng = np.random.default_rng(15271)
    take = rng.integers(0,len(records),size=(5000,len(records)))
    metrics = {}
    fields = {}
    for name in records[0]["summary"]:
        rows = [r["summary"][name] for r in records]
        cols = {k:np.array([row[k] for row in rows],dtype=np.float64) for k in rows[0]}
        fields[name] = cols
        metrics[name] = {k:int(x.sum()) if k!="brier" else float(x.mean()) for k,x in cols.items()}
    paired = {}
    for k in ("contrast","any","quiet","menu"):
        details = {}
        for key in ("verified","identified","success","brier","found"):
            diff = fields["top"][key]-fields[k][key]
            if key in ("success","found"):
                diff = diff/fields["top"]["future"]
            details[key] = dict(mean=float(diff.mean()),interval=np.quantile(diff[take].mean(1),[.025,.975]).tolist())
        paired[k] = details
    return dict(n=len(records),inside=sum(r["within"] for r in records),
                invented=sum(r["candidates"] for r in records),arms=metrics,paired=paired)


def run(args):
    if not 1<=args.count<=4096:
        raise ValueError("bounded validation")
    torch.set_num_threads(1)
    start = time.monotonic()
    model,vocab,meta = restore(args.model)
    def predict(probes):
        return impressions(model,vocab,meta["scale"],probes)
    findings = []
    spent = 0
    for i in range(args.count):
        seed = args.seed+i
        item = investigation.face(seed,args.split)
        spent += len(item.visible.past)+len(item.visible.recent)
        result = encounter(item,seed,predict)
        if result is not None:
            findings.append(result)
        if (i+1)%128==0:
            print(i+1,len(findings),round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    return dict(source=file_id(__file__),actor=file_id(own_probe.__file__),weights=file_id(args.model),
                seed=args.seed,split=args.split,windows=args.count,initial_acts=spent,
                totals=report(findings),records=findings,elapsed=time.monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("--split",choices=("dev","test"),default="dev")
    cli.add_argument("--seed",type=int,default=110203)
    cli.add_argument("--count",type=int,default=128)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
