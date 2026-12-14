"""Evaluator for independent file turns, outside the learner.

Each process sees one fresh set of visible strings. The evaluator alone
knows the grouping, independent permutations, split and environment.
"""
import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
from safetensors.torch import save_file,load_file
import torch

from . import file_scene
from .backbone import file_id
from .file_cell import Choice,assess,matches
from .file_scene import Cabinet,pairs,experiment


def schedule(split,seed,count):
    if (split not in ("dev","test") or count<1 or
            (split=="test" and (seed,count)!=(379637,96))):
        raise ValueError("locked split or unknown protocol")
    cases = list(pairs(split,seed,count))
    ordered = [case for _,both in cases for case in both]
    rng = Random(seed^0x89157BC)
    orders = [rng.sample(range(len(ordered)),len(ordered)) for _ in range(3)]
    return ordered,[k for k,_ in cases],orders


def build(folder,split,seed,count):
    rows,_,orders = schedule(split,seed,count)
    observations = [experiment(case)[0] for case in rows]
    folder.mkdir(exist_ok=False,mode=0o700)
    inputs = []
    for i,order in enumerate(orders):
        where = folder/f"cue{i}.json"
        where.write_text(json.dumps([observations[j][i] for j in order],ensure_ascii=False))
        inputs.append(file_id(where))
    info = dict(split=split,seed=seed,count=count,inputs=inputs,
                code=file_id(__file__),scenario=file_id(file_scene.__file__))
    (folder/"judge.json").write_text(json.dumps(info))
    return info


def stored(folder):
    info = json.loads((folder/"judge.json").read_bytes())
    if (info["code"]!=file_id(__file__) or info["scenario"]!=file_id(file_scene.__file__)
            or [file_id(folder/f"cue{i}.json") for i in range(3)]!=info["inputs"]):
        raise ValueError("different environment or stimuli")
    return info,schedule(info["split"],info["seed"],info["count"])


def shift(x,old,new,swap=False):
    if len(old)!=len(new) or len(x)!=len(old) or sorted(old)!=list(range(len(old))) or sorted(old)!=sorted(new):
        raise ValueError("permutation mismatch")
    index = torch.argsort(torch.tensor(old))
    return x[index[torch.tensor(new)^int(swap)]].contiguous()


def handoff(inputs,path,target,phase):
    info,(_,_,orders) = stored(inputs)
    if phase not in (1,2) or target.exists():
        raise ValueError("wrong step or prior output")
    raw = load_file(str(path))
    if not raw or any(x.ndim!=2 or x.dtype!=torch.float32 or not x.isfinite().all() for x in raw.values()):
        raise ValueError("only FP32 states cross")
    data = {key:shift(x,orders[phase-1],orders[phase]) for key,x in raw.items()}
    if phase==1:
        if any(not key.endswith(".main") for key in raw):
            raise ValueError("first memory must be unique")
        data.update({key[:-4]+"swap_prior":shift(x,orders[0],orders[1],True) for key,x in raw.items()})
    save_file(data,str(target))
    return dict(start=file_id(path),end=file_id(target),step=phase,fields=list(data),design=file_id(inputs/"judge.json"))


def bootstrap(ok,other,kinds):
    # The unit is an intervention pair. Keep intervention counts fixed.
    indices = np.random.default_rng(433039)
    diffs = []
    for kind in file_scene.INTERVENTIONS[:-1]:
        selected = np.array([k==kind for k in kinds])
        if not selected.any():
            raise ValueError("missing active intervention")
        values = np.asarray(ok,dtype=float)[selected]-np.asarray(other,dtype=float)[selected]
        diffs.append(values[indices.integers(len(values),size=(10000,len(values)))])
    draws = np.concatenate(diffs,axis=1).mean(1)
    selected = np.array([k!="irrelevant" for k in kinds])
    return dict(delta=float(np.mean(np.asarray(ok,dtype=float)[selected]-np.asarray(other,dtype=float)[selected])),
                interval=np.quantile(draws,[.025,.975]).tolist())


def execute(cases,out,kinds):
    n = len(cases)
    if (out.word.shape not in ((n,4),(n,5)) or out.forecast.shape!=(n,2) or out.action.shape!=(n,3)
            or any(not torch.isfinite(t).all() for t in out)):
        raise ValueError("malformed decision")
    fixed = out.action.argmax(1).tolist()
    receipts,truth = [],[]
    for case,action in zip(cases,fixed,strict=True):
        with Cabinet(case) as box:
            box.expose()
            box.finish()
            observed = box.execute(action)
            evidence = box.inspect()
            if action<2 and observed!=evidence.paths[action]:
                raise ValueError("actual attempt and verifier disagreed")
            receipts.append(observed)
            truth.append(evidence)
    labels = Choice(torch.tensor([t.language for t in truth]),torch.tensor([t.paths for t in truth],dtype=torch.float32),
                    torch.tensor([t.action for t in truth]))
    metrics = assess(out,labels,kinds)
    metrics.update(readable=receipts.count(True),failed=receipts.count(False),
                   waited=receipts.count(None),off_list=int((out.word.argmax(1)==4).sum()))
    result = matches(out,labels)
    metrics["receipt_groups"] = {}
    for i,kind in enumerate(file_scene.RESULTS):
        rows = torch.tensor([s.terminal==i for s in cases])
        metrics["receipt_groups"][kind] = [int(rows.sum()),*result[rows].sum(0).tolist()]
    predicted = (out.forecast>0).reshape(-1,2,2)
    picked = out.action.argmax(1).reshape(-1,2)
    said = out.word.argmax(1).reshape(-1,2)
    changed = (predicted[:,0]!=predicted[:,1]).any(1)|(picked[:,0]!=picked[:,1])|(said[:,0]!=said[:,1])
    active = torch.tensor([k!="irrelevant" for k in kinds])
    metrics["responses_changed"] = [int(changed[active].sum()),int(changed[~active].sum())]
    paired = result.reshape(-1,2,4).all(1)[:,3].tolist()
    if sum(v for v,k in zip(paired,kinds) if k!="irrelevant")!=metrics["paired"][-1]:
        raise ValueError("pair mismatch")
    return metrics,paired


def group(data,order):
    names = {k.rsplit(".",1)[0] for k in data}
    if not names or set(data)!={f"{key}.{field}" for key in names for field in Choice._fields}:
        raise ValueError("different prediction fields")
    return {key:Choice(*(shift(data[f"{key}.{field}"],order,list(range(len(order)))) for field in Choice._fields))
            for key in sorted(names)}


def score(folder,run):
    info,(cases,kinds,orders) = stored(folder)
    visible = [experiment(case)[0] for case in cases]
    if any(json.loads((folder/f"cue{i}.json").read_bytes())!=[visible[j][i] for j in order]
           for i,order in enumerate(orders)):
        raise ValueError("stimuli disagree with reproduced observations")
    stages = [json.loads((run/f"stage{i}.json").read_bytes()) for i in range(3)]
    for i,record in enumerate(stages):
        if (record["stage"]!=i or record["cue"]!=info["inputs"][i] or
                record["models"]!=stages[0]["models"] or
                record["output"]!=file_id(run/f"out{i}.safetensors")):
            raise ValueError("unmatched experiment")
        if i:
            meta = json.loads((run/f"join{i}.json").read_bytes())
            if (meta["step"]!=i or meta["end"]!=record["prior"] or
                    meta["end"]!=file_id(run/f"in{i}.safetensors") or
                    meta["start"]!=stages[i-1]["output"] or meta["design"]!=file_id(folder/"judge.json")):
                raise ValueError("wrong handoff")
    submitted = group(load_file(str(run/"out2.safetensors")),orders[-1])
    results,marks,diff = {},{},{}
    for key,out in submitted.items():
        results[key],marks[key] = execute(cases,out,kinds)
    for key,bit in marks.items():
        model = key.split(".")[0]
        if key!=model+".main":
            diff[key] = bootstrap(marks[model+".main"],bit,kinds)
    return dict(protocol=info,stages=stages,distinct_histories=len(set(visible)),
                counts=["language","both predictions","choice","all"],
                scores=results,joint_pair_bits=marks,main_minus=diff,
                note="A fresh real file trial for every fixed action. Text UI. 10,000 paired resamples by intervention.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="task",required=True)
    make = sub.add_parser("prepare")
    make.add_argument("inputs",type=Path)
    make.add_argument("--split",choices=("dev","test"),default="dev")
    make.add_argument("--seed",type=int,default=373553)
    make.add_argument("--count",type=int,default=96)
    link = sub.add_parser("pass")
    link.add_argument("inputs",type=Path)
    link.add_argument("path",type=Path)
    link.add_argument("target",type=Path)
    link.add_argument("phase",type=int)
    judge = sub.add_parser("score")
    judge.add_argument("inputs",type=Path)
    judge.add_argument("run",type=Path)
    args = cli.parse_args()
    if args.task=="prepare":
        out = build(args.inputs,args.split,args.seed,args.count)
    elif args.task=="pass":
        out = handoff(args.inputs,args.path,args.target,args.phase)
    else:
        out = score(args.inputs,args.run)
    print(json.dumps(out,indent=2,allow_nan=False))
