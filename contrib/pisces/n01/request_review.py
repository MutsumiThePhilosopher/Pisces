"""Post-release controls and coverage for the no-target-image experiment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from . import inspection_review as review,recall_request,reference_student,surface_lab
from .reference import Query


def read(path,expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("lab record changed")
    return json.loads(raw)


def assess(folder,language,models):
    meta = json.loads(folder.with_suffix(".json").read_bytes())
    truth = read(folder/"answers.json",meta["answers"])
    trace = read(folder.with_name(folder.name+"-choices.json"),meta["digest"])
    records = trace["records"]
    report = recall_request.grade(truth,records)
    if (report!=meta["results"] or meta["weights"]!=trace["models"]
            or truth["seed"]!=meta["seed"] or truth["kind"]!=meta["source"]):
        raise ValueError("summary mismatch")
    out = []
    for i,(answer,record) in enumerate(zip(truth["rows"],records,strict=True)):
        names,text,question,index,missing,kind = surface_lab.handover(language,i)
        q = Query(tuple(names),text,question)
        if (record["question"]!=q.key() or answer["identity"]!=index
                or answer["unknown"]!=missing or kind!=answer["wording"]):
            raise ValueError("request key mismatch")
        options = {"actual":record["scores"],"exchanged":records[i^1]["scores"],
                   **review.read(q,models)}
        methods = {}
        desired = answer["index"]
        cost = answer["cost"]
        proposal = record["advice"]
        for key,scores in options.items():
            prior,pay,gain,chosen,checked = review.simulate(scores,proposal["conditional"],cost,index)
            if key=="actual":
                if (chosen!=record["chosen"] or pay!=answer["paid"] or prior!=proposal["selected"]
                        or abs(gain-proposal["gain"])>1.e-6):
                    raise ValueError("reconstruction failed")
            best = review.argmax(scores)
            methods[key] = dict(read=best==(2 if missing else index),guess=missing and best!=2,
                                before=prior==desired,checked=checked==desired,after=chosen==desired,
                                paid=pay,net=int(chosen==desired)-int(pay)*cost,
                                net_check=int(checked==desired)-cost,
                                saved=pay and chosen==desired and prior!=desired,
                                spoiled=pay and chosen!=desired and prior==desired)
        out.append(dict(kind=kind,missing=missing,verified=answer["verified"],methods=methods))
    # Hold the grader's hidden mapping out of all simulations above.
    return report,out,meta["weights"],meta["digest"]


def combine(groups,models):
    trials,controls,weights,digests = [],[],None,[]
    for path,language in groups:
        metrics,rows,identity,digest = assess(Path(path),int(language),models)
        if digest in digests or weights is not None and identity!=weights:
            raise ValueError("duplicate or incompatible real actor")
        trials.append(metrics)
        controls.extend(rows)
        weights = identity
        digests.append(digest)
    valid = [r for r in controls if r["verified"]]
    if not valid:
        raise ValueError("no verified controls")
    def sum_trials(group):
        return {k:round(sum(t[group][k] for t in trials),6) for k in trials[0][group]}
    return dict(models=weights,inputs=digests,live=sum_trials("all"),verified=sum_trials("verified"),
                moved=sum_trials("moved"),stayed=sum_trials("stayed"),paired=sum_trials("paired"),
                methods=review.totals(valid),
                conditions={name:review.totals([r for r in valid if r["missing"]==flag])
                            for flag,name in ((False,"answered"),(True,"uncertain"))},
                net_minus={k:review.interval(valid,k) for k in ("before","net_check")})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",nargs=2,action="append",required=True)
    p.add_argument("--student",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    readers = {"student":reference_student.load(args.student)} if args.student else {}
    print(json.dumps(combine(args.pair,readers),indent=2,allow_nan=False))
