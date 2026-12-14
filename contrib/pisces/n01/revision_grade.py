"""Independent scoring for follow-up corrections, including actual SQL page attempts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import sqlite3
import time

import numpy as np
from safetensors.torch import load_file
import torch

from . import revision,revision_act,revision_news,stream
from .backbone import file_id,resources


def schedule(split):
    seed = {"test":revision_news.SEED,"dev":112743}[split]
    records = list(revision_news.pairs(split,seed,96))
    keys = tuple(k for k,pair in records)
    visits = [x for k,pair in records for x in pair]
    order = Random(seed+8173).sample(range(len(visits)),len(visits))
    return keys,visits,order


def issue(views,order):
    # A follow-up can be redelivered with the same receipt ID. Filter in
    # the envelope layer. No source identifier enters the neural features.
    current,ignored = [],0
    for j,index in enumerate(order):
        notice = views[index]
        ledger = set()
        for handle in [j+1]*(1+int(j%6==0)):
            if handle in ledger:
                ignored += 1
                continue
            ledger.add(handle)
            current.append(notice.text)
    if len(current)!=len(order):
        raise ValueError("repeat was applied")
    return dict(arrivals=[views[i].scene.observed() for i in order],
                recover=[views[i].question.text for i in order],exchange=current,
                answer=["现在这场活动安排在周几？"]*len(current)),ignored


def deck(folder,split,write):
    kinds,visits,order = schedule(split)
    files,ignored = issue(visits,order)
    if write:
        folder.mkdir(mode=0o700)
    hashes = {}
    for key,payload in files.items():
        path = folder/(key+".json")
        rendered = json.dumps(payload,ensure_ascii=False)
        if write:
            path.write_text(rendered)
        if path.read_text()!=rendered:
            raise ValueError("unaudited material")
        hashes[key] = file_id(path)
    return dict(split=split,source=file_id(revision_news.__file__),data=hashes,pairs=len(kinds),
                duplicated_envelopes_discarded=ignored,conditions=Counter(kinds))


def effects(targets,actions):
    """A deferral neither starts a read nor learns the hidden outcome."""
    if len(targets)!=len(actions):
        raise ValueError("wrong receipt count")
    success,read,miss,wait = [],0,0,0
    db = sqlite3.connect(":memory:")
    try:
        db.execute("create table appointments (activity integer primary key, day integer check(day between 0 and 6))")
        db.executemany("insert into appointments values (?,?)",((i,d) for i,d in enumerate(targets) if d!=7))
        for i,a in enumerate(actions):
            if type(a)!=int or not 0<=a<=7:
                raise ValueError("invalid action")
            if a==7:
                wait += 1
                success.append(targets[i]==7)
            else:
                rows, = db.execute("select count(*) from appointments where activity=? and day=?",(i,a)).fetchone()
                success.append(rows==1)
                read += rows
                miss += 1-rows
    finally:
        db.close()
    return torch.tensor(success),dict(opened=read,empty=miss,wait=wait)


def counts(ok,kinds):
    mask = torch.tensor([k in ("prior","notice") for k in kinds])
    both = ok.reshape(-1,2,4).all(1)
    return dict(n=len(ok),total=ok.sum(0).tolist(),active=int(mask.sum()),paired=both[mask].sum(0).tolist(),
                subgroup={name:both[torch.tensor([k==name for k in kinds])].sum(0).tolist()
                          for name in sorted(set(kinds))})


def paired(ok,alternative,kinds):
    def collapse(rows):
        return np.array(rows[:,-1].reshape(-1,2).all(1).tolist(),dtype=float)
    difference = collapse(ok)-collapse(alternative)
    rng = np.random.default_rng(18327)
    buckets = [difference[np.asarray(kinds)==k] for k in ("notice","prior")]
    scores = np.concatenate([b[rng.integers(len(b),size=(10000,len(b)))] for b in buckets],1)
    return dict(delta=float(np.concatenate(buckets).mean()),interval=np.quantile(scores.mean(1),[.025,.975]).tolist())


def grade(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    protocol = deck(args.folder,args.split,False)
    stems = ("writer","recover","exchange","answer")
    reports = {k:json.loads((args.run/(k+".json")).read_bytes()) for k in stems}
    first = reports["writer"]
    if (first["source"]!=file_id(stream.__file__) or first["arrivals"]!=protocol["data"]["arrivals"]
            or first["memory"]!=file_id(args.run/"writer.safetensors")):
        raise ValueError("incompatible history")
    old = first["memory"]
    for key in stems[1:]:
        report = reports[key]
        if (report["role"]!=key or report["source"]!=file_id(revision_act.__file__)
                or report["base"]["revision"]!=first["base"]["revision"]
                or report["files"]!=dict(prior=old,current=protocol["data"][key],
                                         resolver=first["resolver"],output=file_id(args.run/(key+".safetensors")))):
            raise ValueError("different observer or broken handoff")
        old = report["files"]["output"]
    kinds,events,permutation = schedule(args.split)
    order = torch.tensor(permutation).argsort()
    actual = torch.tensor([e.truth() for e in events])
    prior = torch.tensor([e.previous() for e in events])
    data = load_file(str(args.run/"answer.safetensors"))
    def get(key):
        x = data[key]
        if not torch.isfinite(x).all() or len(x)!=len(events):
            raise ValueError("invalid votes")
        return x[order]
    def inspect(label,truth):
        pages,action,short = [get(label+"."+k) for k in ("pages","action","short")]
        if pages.shape!=(len(events),7) or action.ndim!=1 or short.ndim!=1 or pages.min()<0 or pages.max()>1:
            raise ValueError("invalid prediction")
        ok = revision.all_right(short,pages,action,truth)
        attempt,receipts = effects(truth.tolist(),action.tolist())
        if not torch.equal(ok[:,2],attempt):
            raise ValueError("effect check failed")
        result = dict(effects=receipts,short=counts(ok,kinds),
                      brier=float((pages-torch.nn.functional.one_hot(truth,8)[:,:7]).square().mean()))
        found = dict(short=ok)
        if label+".token" in data:
            token = get(label+".token")
            raw = revision.all_right(token,pages,action,truth)
            limited = revision.all_right(get(label+".choice").argmax(-1),pages,action,truth)
            result.update(raw=counts(raw,kinds),forced=counts(limited,kinds),
                          outside=int((token<0).sum()),confident_wrong=int(((token!=truth)&(get(label+".confidence")>.9)).sum()))
            found.update(raw=raw,forced=limited)
        return result,found
    before,correct = inspect("unchanged",prior)
    old_ok = correct["short"][:,-1]
    changed = actual!=prior
    results,indicators = {},{}
    for method in reports["exchange"]["fields"]:
        row,verdicts = inspect(method,actual)
        for name,ok in verdicts.items():
            row[name]["if_old_right"] = {k:[int(m.sum()),int((ok[:,-1]&m).sum())] for k,m in
                                           [("revision",changed&old_ok),("same",~changed&old_ok)]}
        results[method],indicators[method] = row,verdicts
    comparisons = {}
    for method in list(reports["exchange"]["details"]["training"])+(["matrix"] if "matrix" in results else []):
        for control in (method+"_cut","unchanged"):
            for arm,ok in indicators[method].items():
                if arm in indicators[control]:
                    comparisons[f"{method}.{arm} vs {control}"] = paired(ok,indicators[control][arm],kinds)
    return dict(protocol=protocol,inputs=reports,earlier=before,scores=results,paired=comparisons,
                fields=["words","all seven pages","SQL effect or valid deferral","joint"],
                source=file_id(__file__),elapsed=time.monotonic()-start,resources=resources(),
                limits="The active activity is externally indicated. One relative follow-up, weekday task and first token only.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--split",choices=("dev","test"),required=True)
    cli.add_argument("--run",type=Path)
    cfg = cli.parse_args()
    print(json.dumps(grade(cfg) if cfg.run else deck(cfg.folder,cfg.split,True),indent=2,allow_nan=False))
