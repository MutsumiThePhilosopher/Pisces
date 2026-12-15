"""Re-score identical, visible lab streams. Verify the live actor before reading other choices."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from . import experience,optics,recall_check,recall_pairs,world_fit,world_loop


def visible(path):
    with np.load(path,allow_pickle=False) as f:
        keys = ("rgb","motor","dt","options","goal")
        if set(f.files)!=set(keys):
            raise ValueError("only visible inputs are allowed")
        tensors = [torch.from_numpy(f[k]).unsqueeze(0) for k in keys]
    rgb,motor,dt,options,goal = tensors
    n = options.size(1)
    if (not 4<=n<=6 or rgb.shape!=(1,n+2,100,160,3) or motor.shape!=(1,n+1,7)
            or dt.shape!=(1,n+1) or options.shape!=(1,n,7) or goal.shape!=(1,100,160,3)
            or not dt.isfinite().all() or dt.min()<=0 or not motor.isfinite().all()
            or not options.isfinite().all() or rgb.dtype!=torch.uint8 or goal.dtype!=torch.uint8):
        raise ValueError("invalid synthetic trace")
    return tensors


@torch.inference_mode()
def predict(net,rgb,motor,dt,options,goal):
    s = net.begin(net.expose(rgb[:,0]))
    horizon = dt.new_full((1,),.12)
    for i,cmd in enumerate(motor.unbind(1)):
        p = net.forecast(s,cmd,horizon)
        y,w = optics.compare(rgb[:,i],rgb[:,i+1])
        s,_ = net.learn(s,p,y,w,net.expose(rgb[:,i+1]),dt[:,i])
    proposals = [net.forecast(s,a,horizon) for a in options.unbind(1)]
    digests = [world_loop.fingerprint(t) for p in proposals for t in vars(p).values()]
    seal = sha256("".join(digests).encode()).hexdigest()
    y,w = optics.compare(rgb[:,-1],goal)
    scores = [float(p.compare(y,w,net.c.evidence).score[0]) for p in proposals]
    best = max(range(len(scores)),key=scores.__getitem__)
    return seal,scores,best


def traces(roots):
    for directory in roots:
        metadata,cases = recall_pairs.load(directory)
        for j,(exam,record) in enumerate(cases):
            path = directory/f"visible{j:03d}.npz"
            yield metadata,exam,record,path


def inventory(head,roots):
    net,info = world_fit.load(head)
    digests = []
    items = []
    for meta,a,r,path in traces(roots):
        if meta["weights"]["actor"]!=info["digest"]:
            raise ValueError("wrong reference model")
        stream = visible(path)
        seal,scores,best = predict(net,*stream)
        if seal!=r["forecasts"] or scores!=r["scores"] or best!=r["pick"]:
            raise ValueError("the recorded action is not reproducible")
        digests.append(experience.digest(path))
        if a["verified"]:
            simple = r["controls"]["retrieved"]
            retrieval = max(range(len(simple)),key=simple.__getitem__)
            items.append((path,meta["source"],a["change"],a["index"],r["pick"],retrieval,r["matched"]))
    return dict(actor=info["digest"],reproduced=len(digests),
                visible=sha256("".join(digests).encode()).hexdigest()),items


def summarize(items,choices):
    def subset(ok):
        x = [(int(a==y),int(b==y),int(c==y),int(hit))
             for (_,kind,change,y,a,b,hit),c in zip(items,choices,strict=True) if ok(kind,change)]
        return dict(n=len(x),**{key:sum(v[i] for v in x) for i,key in
                    enumerate(("actor","retrieval","correct","recognized"))})
    results = dict(verified=subset(lambda k,m:True),moved=subset(lambda k,m:m),stayed=subset(lambda k,m:not m))
    for tag in sorted({v[1] for v in items}):
        results[tag] = subset(lambda k,m:k==tag)
        results[tag+"_moved"] = subset(lambda k,m:k==tag and m)
    return results


def evaluate(head,roots,weights):
    stamp = time.monotonic()
    verification,items = inventory(head,roots)
    report = dict(**verification,check_seconds=time.monotonic()-stamp,
                  actor_scores=summarize(items,[q[4] for q in items]),shadows=[])
    for path in weights:
        start = time.monotonic()
        model,info = world_fit.load(path)
        choices = [predict(model,*visible(row[0]))[2] for row in items]
        report["shadows"].append(dict(model=info["digest"],seconds=time.monotonic()-start,
                                      summary=summarize(items,choices)))
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("head",type=Path)
    p.add_argument("labs",type=Path,nargs="+")
    p.add_argument("--weights",type=Path,nargs="*",default=[])
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(evaluate(args.head,args.labs,args.weights),indent=2,allow_nan=False))
