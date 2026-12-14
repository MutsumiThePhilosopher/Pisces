"""Order and ownership. Only this scorer sees the test split and pair structure."""
import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
from safetensors.torch import load_file,save_file
import torch

from . import file_order,file_order_data,file_packets
from .backbone import file_id
from .file_cell import Choice
from .file_order import KINDS
from .order_fit import analyze


def layout():
    trials = list(file_order.pairs("test",2468921,120))
    rows = [v for _,pair in trials for v in pair]
    rng = Random(956371)
    order = tuple(rng.sample(range(len(rows)),len(rows)) for _ in range(3))
    return rows,tuple(k for k,_ in trials),order


def manifest(folder):
    return dict(**file_order_data.version(),judge=file_id(__file__),seed=2468921,pairs=120,
                digests=[file_id(folder/f"cue{i}.json") for i in range(3)])


def seal(folder):
    rows,_,order = layout()
    folder.mkdir(mode=0o700,exist_ok=False)
    material = [file_order.trial(x)[0] for x in rows]
    for k,index in enumerate(order):
        (folder/f"cue{k}.json").write_text(json.dumps([material[i][k] for i in index],ensure_ascii=False))
    record = manifest(folder)
    (folder/"manifest.json").write_text(json.dumps(record))
    return record


def pass_states(folder,run,stage):
    _,_,order = layout()
    if (stage not in (1,2) or
            manifest(folder)!=json.loads((folder/"manifest.json").read_bytes())):
        raise ValueError("wrong handoff")
    old,new = run/f"out{stage-1}.safetensors",run/f"in{stage}.safetensors"
    if new.exists():
        raise FileExistsError("prior allocation")
    src = load_file(str(old))
    if not src or any(x.ndim!=2 or not x.isfinite().all() or x.dtype!=torch.float32 for x in src.values()):
        raise ValueError("only FP32 states")
    z = {key:file_packets.shift(value,order[stage-1],order[stage]) for key,value in src.items()}
    if stage==1:
        if any(not key.endswith(".main") for key in src):
            raise ValueError("unique first issue")
        z.update({key[:-4]+"swap_prior":file_packets.shift(value,order[0],order[1],True)
                  for key,value in src.items()})
    save_file(z,str(new))
    return dict(start=file_id(old),end=file_id(new))


def resample(original,other,kinds):
    delta = np.asarray(original,dtype=float)-np.asarray(other,dtype=float)
    pool = np.random.default_rng(819173)
    results = {}
    draws = []
    def stats(values,rows):
        return dict(delta=float(values.mean()),interval=np.quantile(rows.mean(1),[.025,.975]).tolist())
    for k in KINDS:
        values = delta[np.array([category==k for category in kinds])]
        sample = values[pool.integers(len(values),size=(10000,len(values)))]
        results[k] = stats(values,sample)
        if k in KINDS[:3]:
            draws.append(sample)
    active = delta[np.array([k in KINDS[:3] for k in kinds])]
    results["physical"] = stats(active,np.concatenate(draws,1))
    return results


def replay(rows,result,kinds):
    # Realized attempts are made only after every prediction for every scene
    # is fixed in the output archive. A matched pair uses independent folders.
    attempts = []
    evidence = []
    actions = result.action.argmax(1).tolist()
    for case,action in zip(rows,actions,strict=True):
        _,fact,outcome = file_order.trial(case,action)
        evidence.append(fact)
        attempts.append(outcome)
    truth = Choice(torch.tensor([r.language for r in evidence]),
                   torch.tensor([r.paths for r in evidence],dtype=torch.float32),
                   torch.tensor([r.action for r in evidence]))
    details = analyze(result,truth,kinds)
    details.update(opened=attempts.count(True),failed=attempts.count(False),waited=attempts.count(None))
    return details


def score(folder,run):
    info = manifest(folder)
    if info!=json.loads((folder/"manifest.json").read_bytes()):
        raise ValueError("wrong schedule")
    rows,kinds,order = layout()
    stages = [json.loads((run/f"stage{i}.json").read_bytes()) for i in range(3)]
    material = [r.visible() for r in rows]
    for i,stage in enumerate(stages):
        if (stage["stage"]!=i or stage["cue"]!=info["digests"][i] or stage["models"]!=stages[0]["models"]
                or stage["output"]!=file_id(run/f"out{i}.safetensors") or
                json.loads((folder/f"cue{i}.json").read_bytes())!=[material[j][i] for j in order[i]]):
            raise ValueError("wrong stage")
        if i:
            pair = json.loads((run/f"join{i}.json").read_bytes())
            if (pair["start"]!=stages[i-1]["output"] or pair["end"]!=stage["prior"] or
                    pair["end"]!=file_id(run/f"in{i}.safetensors")):
                raise ValueError("state mismatch")
    proposals = file_packets.group(load_file(str(run/"out2.safetensors")),order[2])
    outcomes,intervals = {},{}
    for name,v in proposals.items():
        if not all(torch.isfinite(x).all() for x in v):
            raise ValueError("nonfinite reply")
        outcomes[name] = replay(rows,v,kinds)
    for name,v in outcomes.items():
        base = name.split(".")[0]+".main"
        if name!=base:
            intervals[base+" minus "+name] = resample(outcomes[base]["joint"],v["joint"],kinds)
    if len(stages[0]["models"])==6:
        for i in (0,1):
            for other in (i+2,i+4):
                a,b = f"m{i}.main",f"m{other}.main"
                intervals[a+" minus "+b] = resample(outcomes[a]["joint"],outcomes[b]["joint"],kinds)
    return dict(protocol=info,stages=stages,distinct=len(set(material)),results=outcomes,paired=intervals,
                fields=["class","both forecasts","action","joint"],timing="decisions sealed before any scoring",
                conditions="order with trace, local order, counts. Two seeds each.",
                scope="generated text and real disposable files. Paired bootstrap within kind. No claim across generators.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("operation",choices=("prepare","pass","score"))
    cli.add_argument("folder",type=Path)
    cli.add_argument("run",nargs="?",type=Path)
    cli.add_argument("--stage",type=int)
    args = cli.parse_args()
    if args.operation=="prepare":
        result = seal(args.folder)
    elif args.operation=="pass":
        result = pass_states(args.folder,args.run,args.stage)
    else:
        result = score(args.folder,args.run)
    print(json.dumps(result,indent=2,allow_nan=False))
