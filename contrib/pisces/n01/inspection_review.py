"""Offline, matched-branch controls for the bounded physical task. Never calls the actor."""
from collections import defaultdict
import argparse
import json
from math import fsum
from pathlib import Path
from random import Random

import torch

from . import cooperation,reference_cache,reference_student,surface_lab
from .reference import Query


def argmax(row):
    return max(range(len(row)),key=row.__getitem__)


def simulate(scores,utilities,cost,true_id):
    # Same approximation as Loop.investigate. Keep the grader's true ID out
    # of the computation of the uninspected choice AND the inspection decision.
    weights = [v+scores[-1]/2 for v in scores[:-1]]
    law = []
    for row in utilities:
        wins = [max(row)-x<=1.e-7 for x in row]
        law.append([float(v)/sum(wins) for v in wins])
    expect = [fsum(w*v for w,v in zip(weights,col)) for col in zip(*law)]
    plain = argmax(expect)
    after = fsum(w*max(row) for w,row in zip(weights,law))
    gain = max(0.,after-max(expect))
    pay = gain>cost+1.e-8
    verified = argmax(utilities[true_id])
    return plain,pay,gain,(verified if pay else plain),verified


def read(q,models):
    order = [n for _,n in reference_student.spans(q)[0] if n>=0]
    def one_hot(i):
        return tuple(float(j==i) for j in range(3))
    result = dict(first=one_hot(order[0]),last=one_hot(order[-1]),uninformed=one_hot(2))
    for key,reader in models.items():
        result[key] = reader(q)
        if isinstance(reader,reference_student.Adapter):
            result[key+"_neutral"] = reader(Query(q.candidates,q.report,"哪一项？"))
    return result


def assess(answers,results,models):
    sequence = results["records"]
    raw = answers["rows"]
    report = cooperation.grade_dialogue(answers,sequence)
    if len(sequence)%2:
        raise ValueError("paired run required")
    rows = []
    for i,(a,r) in enumerate(zip(raw,sequence)):
        handles,statement,question,truth,missing,group = surface_lab.handover(answers["seed"],i)
        other = surface_lab.handover(answers["seed"],i^1)
        if other[:2]!=(handles,statement) or (truth,missing,group)!=(a["identity"],a["unknown"],a["wording"]):
            raise ValueError("invalid word pair")
        q = Query(tuple(handles),statement,question)
        if q.key()!=r["question"]:
            raise ValueError("misaligned record")
        fields = {"actual":r["scores"],"exchanged":sequence[i^1]["scores"],**read(q,models)}
        methods = {}
        for key,scores in fields.items():
            correct = a["index"]
            advise = r["advice"]
            skip,pay,gain,decision,inspect = simulate(scores,advise["conditional"],a["price"],truth)
            if key=="actual" and ((decision,pay,skip)!=(r["chosen"],a["queried"],advise["selected"])
                                  or abs(gain-advise["gain"])>1.e-7):
                raise ValueError("policy reconstruction failed")
            best = argmax(scores)
            methods[key] = dict(read=best==(2 if missing else truth),guess=missing and best!=2,
                                before=skip==correct,checked=inspect==correct,after=decision==correct,
                                paid=pay,net=int(decision==correct)-int(pay)*a["price"],
                                net_check=int(inspect==correct)-a["price"],gain=gain,
                                realized=int(inspect==correct)-int(skip==correct),
                                saved=int(pay and decision==correct and skip!=correct),
                                spoiled=int(pay and decision!=correct and skip==correct))
        rows.append(dict(missing=missing,kind=group,shared=a["same"],price=a["price"],methods=methods))
    return report,rows


def totals(rows):
    if not rows:
        return {}
    out = {}
    for key in rows[0]["methods"]:
        items = [entry["methods"][key] for entry in rows]
        out[key] = dict(n=len(rows),**{k:round(sum(e[k] for e in items),6) for k in items[0]})
    return out


def interval(rows,field):
    """Resample eight wording families, not individual permutations. Descriptive only."""
    by = defaultdict(list)
    for row in rows:
        value = row["methods"]["actual"]
        by[row["kind"]].append(value["net"]-value[field])
    blocks = [sum(e)/len(e) for e in by.values()]
    rng = Random(17329)
    draws = sorted(sum(rng.choices(blocks,k=len(blocks)))/len(blocks) for _ in range(4096))
    return [round(draws[i],6) for i in (102,3993)]


def combine(pairs,models=None):
    rows = []
    stats = []
    records = []
    for answer,output in pairs:
        if records and output["models"]!=records[0]:
            raise ValueError("combine only one actual policy")
        records.append(output["models"])
        report,batch = assess(answer,output,models or {})
        stats.append(report)
        rows.extend(batch)
    result = totals(rows)
    for name,sums in result.items():
        sums["both"] = sum(a["methods"][name]["read"] and b["methods"][name]["read"]
                           for a,b in zip(rows[::2],rows[1::2]) if not a["missing"])
        sums["paired"] = sum(not a["missing"] for a in rows[::2])
    hardware = {k:sum(s["all"][k] for s in stats) for k in ("n","stable","actual","old","paid")}
    hardware.update(strict=sum(s["stable"]["actual"] for s in stats))
    comparisons = {}
    for key in ("shared","missing","price"):
        for v in sorted({row[key] for row in rows}):
            comparisons[str(key)+"_"+str(v)] = totals([r for r in rows if r[key]==v])["actual"]
    return dict(models=records[0],actual_display=hardware,methods=result,conditions=comparisons,
                clusters=len(set(r["kind"] for r in rows)),
                net_minus={v:interval(rows,v) for v in ("before","net_check")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",type=Path,nargs=2,action="append",required=True,metavar=("ANSWERS","CHOICES"))
    p.add_argument("--student",type=Path)
    p.add_argument("--direct",type=Path)
    p.add_argument("--teacher",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    models = {}
    for key,path in (("soft",args.student),("direct",args.direct)):
        if path:
            models[key] = reference_student.load(path)
    if args.teacher:
        models["teacher"] = reference_cache.load(args.teacher)
    groups = [(json.loads(a.read_bytes()),json.loads(b.read_bytes())) for a,b in args.pair]
    print(json.dumps(combine(groups,models),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
