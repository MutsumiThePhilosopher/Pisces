"""Keep experiment grouping and the actual file outcomes outside the frozen LM."""
import argparse
import json
from pathlib import Path
from random import Random
import time

from safetensors.torch import load_file
import torch

from . import file_order,file_packets,file_scene,file_verbal,order_judge
from .backbone import file_id,resources


def schedule(one,two):
    info,(files,primary,_) = file_packets.stored(one)
    if (info["split"]!="test" or order_judge.manifest(two)!=json.loads((two/"manifest.json").read_bytes())):
        raise ValueError("locked input schedule required")
    ordered,kinds,_ = order_judge.layout()
    jobs = [(file_scene.experiment,x) for x in files]+[(file_order.trial,x) for x in ordered]
    permutation = Random(203171).sample(range(len(jobs)),len(jobs))
    return jobs,permutation,tuple(primary),kinds


def deck(one,two,where):
    jobs,index,_,_ = schedule(one,two)
    rows = [operation(case)[0] for operation,case in jobs]
    expected = json.dumps([rows[i] for i in index],ensure_ascii=False)
    with where.open("x") as f:
        f.write(expected)
    return dict(tasks=len(rows),unique=len(set(rows)),observations=file_id(where),
                sources=[file_id(f) for f in (__file__,file_order.__file__,file_scene.__file__)])


def readback(archive,mode,task,order):
    prefix = mode+"."+task+"."
    n = len(order)
    labels = archive[prefix+"token"][order]
    mass = archive[prefix+"mass"][order]
    limited = archive[prefix+"choice"][order]
    k = 4 if task=="belief" else 3
    if (mass.shape!=(n,k) or limited.shape!=mass.shape or labels.shape!=(n,)
            or not limited.isfinite().all() or not mass.isfinite().all() or mass.min()<0
            or not torch.allclose(limited.sum(1),torch.ones(n),atol=1.e-5)
            or labels.min()<-1 or labels.max()>=k or mass.sum(1).max()>1.0001):
        raise ValueError("bad native response")
    return labels,limited,mass


def evaluate(jobs,word,actions,probabilities,kinds,active):
    if len(jobs)!=2*len(kinds):
        raise ValueError("not a full pair")
    # Action outside A/B/C means that no command was issued. A wrong
    # abstention is still counted as a wrong answer even when both files
    # are absent. Invalid letters cannot trigger an arbitrary read.
    truth,effects = [],[]
    for (function,row),pick in zip(jobs,actions.tolist(),strict=True):
        _,fact,outcome = function(row,pick if pick>=0 else 2)
        truth.append(fact)
        effects.append(outcome)
    actual = torch.tensor([x.paths for x in truth])
    lang = word==torch.tensor([x.language for x in truth])
    choice = actions==torch.tensor([x.action for x in truth])
    forecast = probabilities[:,:2]+probabilities[:,2:3]
    paths = ((forecast>.5)==actual).all(1)
    good = torch.stack((lang,paths,choice,lang&paths&choice),1)
    paired = good.reshape(-1,2,4).all(1)
    valid = torch.tensor([k in active for k in kinds])
    by_type = {}
    for key in dict.fromkeys(kinds):
        mask = torch.tensor([k==key for k in kinds])
        by_type[key] = dict(pairs=int(mask.sum()),correct=paired[mask].sum(0).tolist())
    return dict(n=len(jobs),valid=int(valid.sum()),singles=good.sum(0).tolist(),physical=paired[valid].sum(0).tolist(),
                by_kind=by_type,off_list=[int((word<0).sum()),int((actions<0).sum())],
                brier=float((forecast-actual.float()).square().mean()),
                opened=effects.count(True),failed=effects.count(False),deferred=effects.count(None))


def judge(args):
    started = time.monotonic()
    torch.set_num_threads(1)
    jobs,index,primary,secondary = schedule(args.file,args.order)
    rows = json.loads(args.prompts.read_bytes())
    if len(rows)!=len(jobs) or any(list(jobs[j][0](jobs[j][1])[0])!=row for j,row in zip(index,rows,strict=True)):
        raise ValueError("changed prompts")
    record = json.loads(args.run.read_bytes())
    if (record["program"]!=file_id(file_verbal.__file__) or record["rows"]!=file_id(args.prompts)
            or record["votes"]!=file_id(args.output)):
        raise ValueError("mismatched reader or verdict")
    data = load_file(str(args.output))
    order = torch.tensor(index).argsort()
    summary = {}
    for mode in sorted({s.split(".")[0] for s in record["measurements"]}):
        word,p,wm = readback(data,mode,"belief",order)
        choice,q,cm = readback(data,mode,"action",order)
        def assess(w,c):
            k = len(primary)*2
            return dict(files=evaluate(jobs[:k],w[:k],c[:k],p[:k],primary,file_scene.INTERVENTIONS[:3]),
                        ordered=evaluate(jobs[k:],w[k:],c[k:],p[k:],secondary,file_order.KINDS[:3]))
        summary[mode] = dict(native=assess(word,choice),constrained=assess(p.argmax(1),q.argmax(1)),
                             mean_mass=[float(m.sum(1).mean()) for m in (wm,cm)])
    return dict(fields=["word","both marginal forecasts","preferred operation","joint"],scores=summary,
                run=record,scorer=file_id(__file__),resources=resources(),elapsed=time.monotonic()-started,
                limits="The disclosed history is explicit. Both forecasts come from the four-letter normalized distribution, not an independent decoder.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("file",type=Path)
    cli.add_argument("order",type=Path)
    cli.add_argument("prompts",type=Path)
    sub = cli.add_subparsers(dest="operation",required=True)
    sub.add_parser("deck")
    compute = sub.add_parser("score")
    compute.add_argument("run",type=Path)
    compute.add_argument("output",type=Path)
    params = cli.parse_args()
    result = deck(params.file,params.order,params.prompts) if params.operation=="deck" else judge(params)
    print(json.dumps(result,allow_nan=False,indent=2))
