"""Create paired material or reconcile answers. This is the only owner of labels."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from . import rival_cases,rival_turn
from .backbone import file_id,resources
from .rival_cases import twins


def release(seed,count,extra):
    cases = [x for pair in twins(seed,count,extra) for x in pair]
    order = list(range(len(cases)))
    Random(seed+33).shuffle(order)
    prompts = [cases[j].visible() for j in order]
    material = {}
    for label,items in zip(("arrivals","later"),zip(*prompts),strict=True):
        material[label] = json.dumps(items,ensure_ascii=False,separators=(",",":")).encode()
    return cases,torch.tensor(order).argsort(),material


def prepare(root,seed,count,extra):
    root.mkdir(mode=0o700)
    cases,_,data = release(seed,count,extra)
    for k,v in data.items():
        (root/(k+".json")).write_bytes(v)
    plan = dict(seed=seed,count=count,extra=extra,source=file_id(rival_cases.__file__),
                program=file_id(__file__),files={k:sha256(v).hexdigest() for k,v in data.items()})
    (root/"plan.json").write_text(json.dumps(plan,indent=2))
    return plan


def counts(conditions,masks):
    result = {}
    for k,mask in masks.items():
        if not mask.any():
            continue
        result[k] = dict(n=int(mask.sum()),**{key:int((x & mask).sum()) for key,x in conditions.items()})
    return result


def assess(x,cases):
    target = torch.tensor([item.targets for item in cases])
    origin = torch.tensor([item.positions for item in cases])
    n = len(cases)//2
    where = torch.tensor([r.changed for r in cases])
    edit = torch.arange(6)[None]==where[:,None]
    end = torch.tensor([r.final_relevant for r in cases])
    earlier = torch.stack([target[j,k-1] for j,k in enumerate(where)])==7
    masks = dict(all=torch.ones_like(edit),selected=edit,elsewhere=~edit,pending=edit & (target==7),
                 scheduled=edit & (target!=7),trailing=edit & ~end[:,None])
    truth = target[:,:,None]==torch.arange(7)
    totals = {}
    main = None
    for tag,indices in (("same",torch.arange(2*n)),("exchanged",torch.arange(2*n)^1)):
        c,w = x["vote"][indices].max(-1)
        p = x["pages"][indices]
        a = x["action"][indices]
        hit = w==target
        prediction = ((p>.5)==truth).all(-1)
        effect = a==target
        joint = hit & prediction & effect
        conditions = dict(word=hit,forecast=prediction,effect=effect,joint=joint,origin=x["origin"][indices]==origin,
                          confident_errors=(c>.90)&~hit)
        selected = {k:t[edit].view(n,2).all(1) for k,t in conditions.items()}
        pairmask = dict(all=torch.ones(n,dtype=torch.bool),trailing=~end[::2],
                        earlier_unknown=earlier[::2],earlier_set=~earlier[::2])
        mismatch = (w[::2]!=w[1::2])|(a[::2]!=a[1::2])|((p[::2]>.5)!=(p[1::2]>.5)).any(-1)
        totals[tag] = dict(pairs=counts(selected,pairmask),all_six=int(joint.view(n,-1).all(1).sum()),
                           collateral=int((mismatch & ~edit[::2]).sum()),
                           brier=float((p-truth.float()).square().mean()))
        if tag=="same":
            totals[tag]["rows"] = counts(conditions,masks)
            main = selected["joint"].numpy().astype(float)
    return totals,main


def recover(root,stem,plan,ordered,expected):
    reader = json.loads((root/(stem+".json")).read_bytes())
    payload = root/(stem+".safetensors")
    if (reader["phase"]!="read" or reader["program"]!=file_id(rival_turn.__file__)
            or reader["material"]!=plan["files"]["later"] or reader["n"]!=len(ordered)
            or reader["output"]!=file_id(payload)):
        raise ValueError("wrong reader manifest")
    use = None
    if reader["network"] is not None:
        if not expected or reader["network"]!=file_id(expected):
            raise ValueError("wrong comparison")
        with safe_open(expected,framework="pt") as f:
            use = json.loads(f.metadata()["settings"])["surface"]
    elif expected:
        raise ValueError("missing network")
    writer = json.loads((root/("write-"+(use or "base")+".json")).read_bytes())
    if (writer["phase"]!="write" or reader["memory"]!=writer["output"] or writer["inputs"]!=reader["inputs"]
            or reader["bytes"]!=writer["bytes"] or reader["program"]!=writer["program"]
            or writer["material"]!=plan["files"]["arrivals"] or writer["surface"]!=use):
        raise ValueError("incompatible writing")
    values = load_file(payload)
    answers = {}
    for k,v in values.items():
        arm,kind = k.split(".")
        if len(v)!=len(ordered) or not torch.isfinite(v).all():
            raise ValueError("incomplete results")
        answers.setdefault(arm,{})[kind] = v[ordered]
    return answers,dict(reader=reader,writer=writer)


def evaluate(root,methods,models):
    plan = json.loads((root/"plan.json").read_bytes())
    if (file_id(rival_cases.__file__)!=plan["source"] or file_id(__file__)!=plan["program"] or
            len(methods)!=1+len(models) or len(set(methods))!=len(methods)):
        raise ValueError("invalid protocol")
    seed,n = plan["seed"],plan["count"]
    cases,ordered,source = release(seed,n,plan["extra"])
    if plan["files"]!={k:sha256(v).hexdigest() for k,v in source.items()}:
        raise ValueError("unmatched episodes")
    reports,hits,manifests = {},{},{}
    for label,expected in zip(methods,[None,*models],strict=True):
        answers,manifests[label] = recover(root,label,plan,ordered,expected)
        for arm,x in answers.items():
            key = label+"."+arm
            reports[key],hits[key] = assess(x,cases)
    paired = {}
    take = np.random.default_rng(924321).integers(0,n,size=(5000,n))
    for label in methods[1:]:
        main = label+".new"
        for key,vector in hits.items():
            if key!=main and (key.startswith(label+".") or key.endswith(".base") or key.endswith(".new")):
                delta = hits[main]-vector
                paired[main+"-"+key] = dict(mean=float(delta.mean()),gain=int((delta>0).sum()),
                                             loss=int((delta<0).sum()),
                                             interval=np.quantile(delta[take].mean(1),[.025,.975]).tolist())
    return dict(plan=plan,manifests=manifests,methods=reports,compared=paired,resources=resources())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--count",type=int,default=384)
    p.add_argument("--extra",action="store_true")
    p.add_argument("--methods",nargs="+")
    p.add_argument("--models",nargs="+",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    report = evaluate(args.root,args.methods,args.models) if args.methods else prepare(
        args.root,args.seed,args.count,args.extra)
    print(json.dumps(report,indent=2,allow_nan=False))
