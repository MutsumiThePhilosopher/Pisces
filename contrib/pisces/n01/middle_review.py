"""Read-only, matched scoring of a release chain. No policy or executor.

Rank by mean causal NLL of each complete option including its terminator,
with identical prompt, options and generation vocabulary across conditions.
Do not present conditional scoring as free-generation or future performance.
"""
from collections import Counter,defaultdict
import argparse
import math
import json
import os
from pathlib import Path
import statistics
import time

import torch

from . import middle_fit as fit,middle_forward as path,backbone
from .conjecture import digest,canonical
from .learning_material import prompt


def identity(expr):
    return digest([expr["id"],expr["query"],expr["answers"],expr["when"]])


def summary(entries):
    n = len(entries)
    if not n:
        raise ValueError("empty score")
    return dict(count=n,nll=statistics.mean(e["loss"] for e in entries),
                accuracy=sum(e["ranked"] for e in entries)/n,
                exact=sum(e["forced_exact"] for e in entries)/n,
                margin=statistics.mean(e["margin"] for e in entries),
                tokens=sum(e["tokens"] for e in entries),
                sources=len({e["source"] for e in entries}))


@torch.no_grad()
def score(e,row,full,active):
    t = time.monotonic()
    bank,proof = e.bank(row) if active else (None,None)
    losses = []
    for option in row["answers"]:
        piece,start,y,key = e.get(row,full,option)
        out = path.suffix(e.model,e.reader,bank,piece,master=e.master,recompute=False)
        loss,right = path.loss(e.model,out,start,y)
        if not torch.isfinite(loss):
            raise ArithmeticError("nonfinite score")
        losses.append(float(loss))
        if option==row["answer"]:
            exact = right==len(y)
            target = row["answers"].index(option)
            length = len(y)
            shift = start
            causal = key
    loss = losses[target]
    margin = min(v for j,v in enumerate(losses) if j!=target)-loss
    return dict(id=row["id"],split=row["split"],kind=row["kind"],source=row["source"],
             query=digest(prompt(row,full)),case=row["case"],ground=target,
             candidate=digest(row["answers"]),best=losses.index(min(losses)),
             full=full,active=active,bank=digest(proof) if proof else None,
             shift=shift,tokens=length,causal=causal,loss=loss,losses=losses,margin=margin,
             ranked=bool(margin>0),forced_exact=exact,runtime_s=time.monotonic()-t)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups["total"].append(r)
        groups[r["kind"]].append(r)
        if r["kind"]=="process":
            groups["process/"+r["case"]].append(r)
        if r["kind"]=="disposition":
            groups["outcome/"+str(r["ground"])].append(r)
    return {k:summary(v) for k,v in groups.items()}


def discriminate(rows):
    # Identical written question; only the earlier evidence differs.
    paired = defaultdict(list)
    for r in rows:
        paired[(r["source"],r["query"])].append(r)
    groups = defaultdict(Counter)
    for batch in paired.values():
        if len(batch)!=2 or batch[0]["ground"]==batch[1]["ground"]:
            continue
        a,b = batch
        key = a["kind"]
        g = groups[key]
        g["matched_pairs"] += 1
        g["argmax_changed"] += a["best"]!=b["best"]
        g["both_right"] += a["ranked"] and b["ranked"]
        g["direction"] += (a["margin"]+b["margin"])>1.e-5
    return dict(groups)


def rollup(entries):
    conditions = defaultdict(list)
    for r in entries:
        name = "full" if r["full"] else "limited"
        name += "/read" if r["active"] else "/closed"
        conditions[name].append(r)
    return {k:dict(**summarize(v),pairs=discriminate(v)) for k,v in conditions.items()}


def compare(current,baseline):
    # Do not silently drop missed or truncated examples.
    by_id = {(r["id"],r["full"]):r for r in baseline}
    if not baseline or len(by_id)!=len(baseline) or not current:
        raise ValueError("one baseline per matched question required")
    for mode in {r["active"] for r in current}:
        keys = [(r["id"],r["full"]) for r in current if r["active"]==mode]
        if len(keys)!=len(by_id) or set(keys)!=set(by_id):
            raise ValueError("incomplete comparison")
    out = []
    for r in current:
        b = by_id[r["id"],r["full"]]
        for k in ("split","query","causal","candidate","ground","source"):
            if b[k]!=r[k]:
                raise ValueError("changed input or target")
        out.append(dict(id=r["id"],delta=r["loss"]-b["loss"],full=r["full"],
                active=r["active"],base=b["ranked"],candidate=r["ranked"]))
    return out


def evaluate(args):
    opts = fit.read(args.budget)
    torch.manual_seed(opts["seed"])
    e = fit.Engine(args.language,opts)
    sets = {"public":fit.rows(args.public,opts["public"])}
    if args.personal:
        identity = fit.read(args.personal/"lineage.json")["seal"]
        sets["personal"] = fit.rows(args.personal/"personal.jsonl",identity)
    root = args.output
    root.mkdir(mode=0o700)
    for stage in args.versions:
        if stage=="origin":
            e.master = None
            version = opts["original"]
        else:
            meta = e.restore(args.owner/stage)
            if meta["budget"]!=fit.seal(args.budget):
                raise ValueError("unapproved budget")
            version = digest(meta)
        for group,examples in sets.items():
            cases = [x for x in examples if x["split"]==args.split]
            runs = [False] if stage=="origin" else [True]
            if e.master is not None and (group=="personal" or args.closed_public):
                runs.append(False)
            rows = []
            key = group+"-"+stage
            start = time.monotonic()
            for row in cases:
                for full in (False,True):
                    for active in runs:
                        z = score(e,row,full,active)
                        rows.append(z)
                        fit.emit(root/(key+".jsonl"),z,"a")
            blob = dict(group=group,stage=stage,version=version,split=args.split,
                        engine=e.info,rows=digest(rows),scores=rollup(rows),
                        elapsed=time.monotonic()-start,**backbone.resources())
            fit.emit(root/(key+".json"),blob)
            print(canonical(dict(event=key,time=blob["elapsed"],
                      stats={k:v["total"] for k,v in blob["scores"].items()})),flush=True)


def report(root,group,label,part):
    name = group+"-"+label
    blob = fit.read(root/(name+".json"))
    rows = [json.loads(s) for s in (root/(name+".jsonl")).read_bytes().splitlines()]
    if blob["split"]!=part or digest(rows)!=blob["rows"] or rollup(rows)!=blob["scores"]:
        raise ValueError("corrupt score or wrong split")
    return blob,rows


def criteria(base,target):
    """Preregistered direct retention over the intact-evidence questions."""
    first = base["scores"]["full/closed"]["total"]
    last = target["scores"]["full/read"]["total"]
    return dict(nll=last["nll"]-first["nll"],accuracy=last["accuracy"]-first["accuracy"],
                retained=last["nll"]<=first["nll"]+.1 and last["accuracy"]>=first["accuracy"]-.05)


def readable(base,target):
    before = base["scores"]["limited/closed"]
    after = target["scores"]["limited/read"]
    improvements = {k:before[k]["nll"]-v["nll"] for k,v in after.items()
                        if k not in ("pairs","total") and v["accuracy"]>0}
    good = [k for k,v in improvements.items() if v>0]
    pairs = after["pairs"]
    return dict(improvements=improvements,paired=pairs,
             semantic=any(k in good for k in ("manual","version","provenance","revision","source")),
             process=any(k.startswith("process") for k in good),
             effect=any(v.get("direction",0)>0 for v in pairs.values()))


def complete(blob,rows,examples,modes):
    """Match every score, including misses, to the exact approved field."""
    expected = {r["id"]:r for r in examples if r["split"]==blob["split"]}
    labels = Counter((r["id"],r["full"],r["active"]) for r in rows)
    if labels!=Counter((k,f,v) for k in expected for f in (True,False) for v in modes):
        raise ValueError("cohort changed or arm missing")
    for result in rows:
        sample = expected[result["id"]]
        index = sample["answers"].index(sample["answer"])
        losses = result["losses"]
        if (len(losses)!=len(sample["answers"]) or not all(math.isfinite(x) and x>=0 for x in losses)
                or result["loss"]!=losses[index] or result["ground"]!=index
                or result["best"]!=losses.index(min(losses)) or not result["tokens"]
                or result["margin"]!=min(x for j,x in enumerate(losses) if j!=index)-losses[index]
                or result["ranked"]!=(result["margin"]>0) or not result["shift"]
                or result["query"]!=digest(prompt(sample,result["full"]))
                or result["candidate"]!=digest(sample["answers"])
                or bool(result["bank"])!=result["active"]
                or any(result[k]!=sample[k] for k in ("split","kind","source","case"))):
            raise ValueError("score or target changed")


def closed_comparison(after,before,examples,split):
    """The proposal itself is present. No past index or additional reader.

    A second no-proposal check measures changes in the unconditional class
    prior. Include the whole group to avoid selecting only favorable rows.
    """
    lookup = {r["id"]:r for r in examples if r["split"]==split}
    base = {(r["id"],r["full"]):r for r in before}
    selected = [r for r in after if not r["active"]]
    compare(selected,before)
    now = {(r["id"],r["full"]):r for r in selected}
    effects = []
    for key,row in sorted(lookup.items(),key=lambda z:z[1]["proof"]["state_seq"]):
        start = base[key,True]
        end = now[key,True]
        gain = start["loss"]-end["loss"]
        prior = base[key,False]["loss"]-now[key,False]["loss"]
        effects.append(dict(at=row["proof"]["state_seq"],target=row["proof"]["target_seq"],
            option=start["ground"],prefix=start["causal"],before=start["loss"],after=end["loss"],
            margin=end["margin"]-start["margin"],rank_before=start["ranked"],
            rank_after=end["ranked"],gain=gain,prior_shift=prior,conditional_gain=gain-prior))
    return dict(count=len(effects),better=sum(x["gain"]>0 for x in effects),
                worse=sum(x["gain"]<0 for x in effects),
                gain=statistics.mean(x["gain"] for x in effects),
                conditional_gain=statistics.mean(x["conditional_gain"] for x in effects),
                positive_with_context=sum(x["gain"]>0 and x["conditional_gain"]>0 for x in effects),
                cases=effects)


def acceptance(owner,review_dir,phases,public,personal,budget):
    """Read the single held check, including the independent ablation.

    This routine does not optimize the model or generate a new split.
    A positive result is limited to complete-field historical scoring.
    """
    materials = {"public":public,"personal":personal}
    versions = {"origin":budget["original"]}
    models = {}
    for phase in phases:
        blob = fit.read(owner/phase/"manifest.json")
        versions[phase] = digest(blob)
        models[phase] = blob
    initial = phases[phases.index("personal")-1]
    result = {}
    scores,raw = {},{}
    for group,examples in materials.items():
        scores[group],raw[group] = {},{}
        for stage,v in versions.items():
            b,rows = report(review_dir,group,stage,"test")
            if b["version"]!=v or b["group"]!=group or b["stage"]!=stage:
                raise ValueError("unmatched evaluation version")
            modes = (False,) if stage=="origin" else (True,False) if models[stage]["master"] else (True,)
            complete(b,rows,examples,modes)
            scores[group][stage],raw[group][stage] = b,rows
            compare(rows,raw[group]["origin"])
        result[group] = {k:dict(version=b["version"],scores=b["scores"],rows=b["rows"],
                         retention=criteria(scores[group]["origin"],b) if k!="origin" else None)
                        for k,b in scores[group].items()}
    public_score = scores["public"]
    read = {k:readable(public_score["origin"],public_score[k]) for k in phases}
    def effective(k):
        return all(read[k][v] for v in ("semantic","process","effect"))
    def loss(k):
        return scores["personal"][k]["scores"]["limited/read"]["total"]["nll"]
    final = phases[-1]
    paired = closed_comparison(raw["personal"][final],raw["personal"]["origin"],personal,"test")
    retained = all(result[g][final]["retention"]["retained"] for g in result)
    credit = {}
    for name,item in models.items():
        needed = ("writer","reader","query","context")
        if item["master"] or name=="personal":
            needed += ("temporal","local")
        if item["master"]:
            needed += ("matrix",)
        credit[name] = all(item["gradients"][k]>0 for k in needed)
    g5 = effective(initial) and credit[initial]
    # The joint read must still transmit public information and improve
    # personal discrimination compared with the public prewarm alone.
    adaptation = loss(initial)-loss("personal")
    effect = loss(initial)-loss(final)
    # A shift of the unconditional class prior alone cannot count as
    # retention of an experience. Require an improvement in the presence
    # of a real proposal above the no-proposal shift on the same field.
    g6 = bool(g5 and retained and effective(final) and adaptation>0 and effect>0 and
              paired["positive_with_context"] and models[final]["changed"] and all(credit.values()))
    return dict(prewarm=initial,service=final,versions=versions,conditions=result,readability=read,
                gain_personal=adaptation,gain_joint=effect,retained=retained,credit=credit,
                ablated=paired,pretrained=bool(g5),consolidated=g6)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    for arg in ("language","budget","public","owner","output"):
        ap.add_argument(arg,type=Path)
    ap.add_argument("split",choices=("dev","test"))
    ap.add_argument("versions",nargs="+",choices=("origin","public","personal","joint","correction"))
    ap.add_argument("--personal",type=Path)
    ap.add_argument("--closed-public",action="store_true")
    args = ap.parse_args()
    with fit.owner(args.owner):
        evaluate(args)


if __name__=="__main__":
    main()
