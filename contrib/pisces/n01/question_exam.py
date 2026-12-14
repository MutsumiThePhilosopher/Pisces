"""Measure discriminating power and the outcomes of later file searches separately."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import investigation,investigation_reader,opinion,question_bank,question_choice
from .backbone import file_id,resources
from .discovery import Experience
from .discovery_actor import decide,recollect
from .discovery_room import Table
from .discovery_study import audit
from .discovery_tools import Folder
from .question_bank import SEED,actor,benchmark,public,variants


def consult(path,bank,model):
    report = json.loads(path.read_bytes())
    if (report["program"]!=file_id(opinion.__file__) or report["questions"]!=file_id(bank)
            or report["model"]!="Qwen/Qwen3.5-"+model or report["count"]!=len(report["answers"])
            or report["stage"]!="opinions"):
        raise ValueError("incompatible judgments")
    forecasts = report["answers"]
    if any(f[1] not in (-1,0,1) for f in forecasts):
        raise ValueError("invalid native category")
    return torch.tensor([f[0] for f in forecasts]).reshape(-1,2),report["outside"]


def effects(probe,modes):
    # Audit only. Each file is ordinary, empty, and in its own scratch directory.
    with Folder() as folder:
        return tuple(folder.contains(probe,mode) for mode in modes)


def interact(methods,item,inputs,predict):
    """One real response per active arm. Keep all imagined results out of experience."""
    masses,actual = {},{}
    for key,(probe,guess) in methods.items():
        belief = recollect(inputs,.18)[0]
        answer = None
        if probe is not None:
            prior = predict([probe])[0]
            with Folder() as folder:
                answer = folder.contains(probe,item.live)
            belief.observe(Experience(1002,prior,answer))
        masses[key] = belief.mass
        actual[key] = answer
    future = predict(list(item.future))[None]
    locked = {k:decide(mass[None],future) for k,mass in masses.items()}
    receipts = {}
    for name,(_,policy) in locked.items():
        with Table([item]) as table:
            receipts[name] = table.execute(policy)[0]
    return locked,actual,masses,receipts


def justify(actions,receipts,world):
    if len(actions)!=len(receipts) or len(actions)!=len(world):
        raise ValueError("missing consequences")
    result = []
    for j,choice in enumerate(actions):
        if choice==2:
            if receipts[j] is not None:
                raise ValueError("pass has no receipt")
            result.append(not bool(world[j].any()))
        elif choice in (0,1) and receipts[j] is bool(world[j,choice]):
            result.append(receipts[j])
        else:
            raise ValueError("bad search result")
    return result


def evaluate(question,inputs,item,options,first,second,seed,language=None,free=None):
    pair = question.hypotheses
    p,q = (predict(list(options))[:,list(pair)] for predict in (first,second)) if options else (
        torch.empty(0,2),torch.empty(0,2))
    proposed,panels = question_choice.offers(p,q,seed,language=language)
    methods = {name:(options[b.index],b.predictions) if b else (None,None)
               for name,b in proposed.items()}
    if free is not None:
        response = investigation.parse(free["manual"]["text"],question)
        seen = (*item.visible.past,*item.visible.recent)
        methods["free"] = (response if response is not None and response[0] not in seen
                           and response[1][0]!=response[1][1] else (None,None))
    forecasts,actual,masses,receipts = interact(methods,item,inputs,first)
    # All choices and live effects have been recorded. Only the examiner
    # gets to test both hypothetical tools, including abandoned candidates.
    truth,_ = audit([item],first)
    outcomes = {x:effects(x,pair) for x in options}
    distinguishable = sum(a!=b for a,b in outcomes.values())
    stats = {}
    for name,(probe,guess) in methods.items():
        prediction,actions = forecasts[name]
        response = receipts[name]
        correct = justify(actions[0],response,truth[0])
        test = None
        if probe is not None:
            test = outcomes[probe] if probe in outcomes else effects(probe,pair)
            if item.live in pair and test[pair.index(item.live)]!=actual[name]:
                raise ValueError("new evidence did not match subsequent audit")
        valid = test is not None and test[0]!=test[1]
        stats[name] = dict(asked=int(probe is not None),different=int(valid),
                           verified=int(valid and guess==test),identified=int(int(masses[name].argmax())==item.live),
                           success=sum(correct),found=sum(t is True for t in response),
                           brier=float((prediction-truth.float()).square().mean()),choices=correct)
    quiet = tuple(stats["quiet"]["choices"])
    for stat in stats.values():
        scores = list(zip(stat["choices"],quiet,strict=True))
        stat.update(repaired=sum(a and not b for a,b in scores),spoiled=sum(b and not a for a,b in scores))
        del stat["choices"]
    labels = torch.tensor(list(outcomes.values()),dtype=torch.float32).reshape(-1,2)
    metrics = {k:dict(hits=int(((p>.5)==labels).sum()),square=float((p-labels).square().sum()))
               for k,p in panels.items()}
    overlap = sum(x in item.future for x in options)
    return dict(actual_in_pair=item.live in pair,candidates=len(options),separating=distinguishable,
                predictions=metrics,exact_reuse=overlap,arms=stats)


def scores(rows):
    if not rows:
        return dict(n=0)
    count = len(rows)
    first = rows[0]
    groups = np.random.default_rng(34154).integers(count,size=(5000,count))
    metrics = {}
    base = np.array([r["arms"]["quiet"]["success"] for r in rows])
    index = np.array([r["arms"]["first"]["verified"] for r in rows])
    for name in first["arms"]:
        panels = [r["arms"][name] for r in rows]
        if any(not 0<=x["verified"]<=x["different"]<=x["asked"]<=1 for x in panels):
            raise ValueError("invalid score")
        out = {k:sum(x[k] for x in panels) for k in panels[0] if k!="brier"}
        out["mean_brier"] = sum(x["brier"] for x in panels)/count
        def pair(d):
            interval = np.quantile(d[groups].mean(1),[.025,.975]).tolist()
            return dict(delta=float(d.mean()),interval=interval)
        out["verified_vs_first"] = pair(np.array([x["verified"] for x in panels])-index)
        out["future_vs_quiet"] = pair(np.array([x["success"] for x in panels])-base)
        if out["success"]-int(base.sum())!=out["repaired"]-out["spoiled"]:
            raise ValueError("inconsistent paired changes")
        metrics[name] = out
    total = sum(r["candidates"]*2 for r in rows)
    forecasts = {key:dict(correct=sum(r["predictions"][key]["hits"] for r in rows),
                          brier=sum(r["predictions"][key]["square"] for r in rows)/max(1,total))
                 for key in first["predictions"]}
    return dict(n=count,predictions=total,future=6*count,forecasts=forecasts,metrics=metrics,
                candidates=dict(Counter(str(r["candidates"]) for r in rows)),
                possible=sum(r["separating"]>0 for r in rows),overlap=sum(r["exact_reuse"] for r in rows))


def diagnostic(args,a,b):
    setup,topics,bank,free = [json.loads(path.read_bytes()) for path in
                               (args.setup,args.questions,args.bank,args.free)]
    if (setup["weights"]!=file_id(args.first) or setup["questions"]!=file_id(args.questions)
            or free["questions"]!=setup["questions"] or free["source"]!=file_id(investigation_reader.__file__)
            or free["base"]["model"]!="Qwen/Qwen3.5-4B"):
        raise ValueError("unaudited material")
    panels,outside = {},{}
    for name,path,model in [("small",args.small,"0.8B"),("large",args.large,"4B")]:
        panels[name],outside[name] = consult(path,args.bank,model)
    tasks = benchmark(setup,topics,a)
    rows = []
    start = 0
    for i,(row,expected,answer) in enumerate(zip(tasks,bank,free["answers"],strict=True)):
        q,inputs,env,items = row
        if public(q.hypotheses,items)!=expected:
            raise ValueError("candidate mismatch")
        end = start+len(items)
        language = {k:p[start:end] for k,p in panels.items()}
        rows.append(evaluate(q,inputs,env,items,a,b,SEED+i+192,language,answer))
        start = end
    if any(len(x)!=start for x in panels.values()):
        raise ValueError("extra guesses")
    return rows,dict(outside=outside,inputs=[file_id(p) for p in (args.bank,args.setup,args.questions,
                                                                args.free,args.small,args.large)])


def repeat(args,a,b):
    if not 8<=args.count<=2048:
        raise ValueError("bounded repeat only")
    rows = []
    calls = 0
    for j in range(args.count):
        q,inputs,n = investigation.encounter(args.seed+j,"test",a)
        calls += n
        if q is not None:
            item = investigation.face(args.seed+j,"test")
            options = variants(item.visible,SEED+j)
            rows.append(evaluate(q,inputs,item,options,a,b,SEED+j+192))
    return rows,dict(seed=args.seed,total=args.count,initial_calls=calls)


def run(args):
    start = time.monotonic()
    torch.set_num_threads(1)
    first,second = actor(args.first),actor(args.second)
    results,inputs = (diagnostic if args.mode=="compare" else repeat)(args,first,second)
    return dict(source=file_id(__file__),role=file_id(question_choice.__file__),bank=file_id(question_bank.__file__),
                first=file_id(args.first),second=file_id(args.second),mode=args.mode,
                setup=inputs,summary=scores(results),within=scores([r for r in results if r["actual_in_pair"]]),
                outside=scores([r for r in results if not r["actual_in_pair"]]),rows=results,
                resources=resources(),elapsed=time.monotonic()-start)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("first",type=Path)
    p.add_argument("second",type=Path)
    stages = p.add_subparsers(dest="mode",required=True)
    r = stages.add_parser("repeat")
    r.add_argument("--count",type=int,default=1024)
    r.add_argument("--seed",type=int,default=7510943)
    c = stages.add_parser("compare")
    for name in ("setup","questions","bank","free","small","large"):
        c.add_argument(name,type=Path)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
