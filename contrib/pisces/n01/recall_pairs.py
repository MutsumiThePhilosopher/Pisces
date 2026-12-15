"""Analyze two agents' real receipts on paired, separately rendered lab scenes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

from .recall_trial import grade


def load(path):
    def read(p,digest):
        body = p.read_bytes()
        if hashlib.sha256(body).hexdigest()!=digest:
            raise ValueError("holdout or records changed")
        return json.loads(body)
    meta = json.loads(path.with_suffix(".json").read_bytes())
    exam = read(path/"answers.json",meta["answers"])
    acts = read(path.with_name(path.name+"-choices.json"),meta["digest"])
    if ((exam["kind"],exam["seed"])!=(meta["source"],meta["seed"]) or acts["models"]!=meta["weights"]
            or grade(exam,acts["records"])!=meta["results"]):
        raise ValueError("inconsistent summary")
    return meta, list(zip(exam["rows"],acts["records"],strict=True))


def sign_test(win,loss):
    total = win+loss
    tail = sum(math.comb(total,k) for k in range(min(win,loss)+1))
    return min(1.,2*tail/(2**total))


def report(pairs):
    if not pairs:
        return dict(n=0)
    rng = random.Random(53535)
    n = len(pairs)
    before,after = map(sum,zip(*pairs))
    delta = [int(b)-int(a) for a,b in pairs]
    win,loss = delta.count(1),delta.count(-1)
    spread = sorted(sum(rng.choices(delta,k=n))/n for _ in range(4000))
    return dict(n=n,before=before,after=after,win=win,loss=loss,mean=sum(delta)/n,
                interval=[spread[99],spread[3899]],p=sign_test(win,loss))


def compare(sets):
    active = None
    groups = {name:[] for name in ("all","verified","moved","stayed","unchanged_trial","external","own")}
    inputs = []
    seen = set()
    for left,right in sets:
        prior,first = load(left)
        post,second = load(right)
        models = prior["weights"]["actor"],post["weights"]["actor"]
        if (active and models!=active or models[0]==models[1] or
            any(prior[k]!=post[k] for k in ("ref","actor","source","seed")) or prior["seed"] in seen):
            raise ValueError("mismatched protocols or duplicate pair")
        seen.add(prior["seed"])
        active = models
        inputs.append(dict(app=prior["source"],seed=prior["seed"],digests=[prior["digest"],post["digest"]]))
        for (a,x),(b,y) in zip(first,second,strict=True):
            if not a["spaced"] or not b["spaced"] or any(
                    a[key]!=b[key] for key in ("treatment","count")):
                raise ValueError("condition or timing changed")
            result = a["touched"]<=.2,b["touched"]<=.2
            groups["all"].append(result)
            if (not a["verified"] or not b["verified"] or x["stimulus"]!=y["stimulus"]
                    or a["audit"]["mapping"]!=b["audit"]["mapping"]):
                continue
            if any(a[key]!=b[key] for key in ("index","old","change","prior")):
                raise ValueError("paired truth mismatch")
            groups["verified"].append(result)
            groups["moved" if a["change"] else "stayed"].append(result)
            groups["unchanged_trial" if a["treatment"]=="same" else a["treatment"]].append(result)
    return dict(models=active,inputs=inputs,paired={k:report(v) for k,v in groups.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair",type=Path,nargs=2,action="append",required=True)
    args = p.parse_args()
    print(json.dumps(compare(args.pair),indent=2,allow_nan=False))
