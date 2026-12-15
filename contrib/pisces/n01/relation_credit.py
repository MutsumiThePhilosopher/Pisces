"""Attribute a composite log score to its recurrent part, prior mass, and posterior shift.

For each *given* action and receipt, log p(y) = log p(y|R) + log p(R)
- log p(R|y), where R is the union of the recurrent components. This
identity also holds for the tempered likelihood used in Prediction.compare.
Partial sums explain a completed prediction, they are not deployable policies.
"""
import argparse
import json
from pathlib import Path
import time

import torch

from . import experience,optics,world_check,world_fit


def parts(pred,y,w,net):
    fb = pred.compare(y,w,net.c.evidence)
    n = net.c.branches
    scale = w.amax(-1).sum(1).clamp(1,net.c.evidence)
    prior = pred.log_prior[:,:n].logsumexp(1)
    post = fb.posterior[:,:n].logsumexp(1)
    normal = pred.log_prior[:,:n].log_softmax(1)
    recurrent = (normal+scale[:,None]*fb.branch_scores[:,:n]).logsumexp(1)/scale
    values = torch.stack([recurrent,prior/scale,-post/scale,fb.score],1)
    torch.testing.assert_close(values[:,:3].sum(1),fb.score,atol=.00002,rtol=.00001)
    return values


@torch.inference_mode()
def collect(net,path):
    batches = []
    for rgb,motor,dt in experience.load_series(path):
        state = net.begin(net.expose(rgb[:,0]))
        horizon = dt.new_full((len(dt),),.08)
        known = torch.zeros(len(dt),dtype=torch.bool)
        for i,a in enumerate(motor.unbind(1)):
            pred = net.forecast(state,a,horizon)
            rival = net.forecast(state,world_check.reverse(a),horizon)
            y,w = optics.compare(rgb[:,i],rgb[:,i+1])
            hit = (world_check.robust_y(y,w)!=0)&a[:,3].ne(0)
            mask = known&hit
            first,second = parts(pred,y,w,net),parts(rival,y,w,net)
            batches.append((first-second)[mask])
            known |= hit
            state,_ = net.learn(state,pred,y,w,net.expose(rgb[:,i+1]),dt[:,i])
    return torch.cat(batches)


def summarize(terms):
    base,prior,extra,full = terms.unbind(1)
    def describe(select):
        n = int(select.sum())
        if not n:
            return dict(n=0)
        return dict(n=n,base=int((select&(base>0)).sum()),
                    with_prior=int((select&(base+prior>0)).sum()),
                    with_posterior=int((select&(base+extra>0)).sum()),full=int((select&(full>0)).sum()),
                    mean=[round(v,6) for v in terms[select].mean(0).tolist()],
                    mean_absolute=[round(v,6) for v in terms[select].abs().mean(0).tolist()])
    return dict(all=describe(torch.ones_like(base,dtype=torch.bool)),lost=describe((base>0)&(full<=0)),
                gained=describe((base<=0)&(full>0)))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("weights",type=Path,nargs="+")
    args = p.parse_args()
    path = args.directory/"summary.json"
    if json.loads(path.read_bytes())["split"]!="dev":
        raise ValueError("development sample required")
    torch.set_num_threads(1)
    results = []
    for checkpoint in args.weights:
        start = time.monotonic()
        network,meta = world_fit.load(checkpoint)
        results.append(dict(model=meta["digest"],results=summarize(collect(network,args.directory)),
                            seconds=time.monotonic()-start))
    print(json.dumps(dict(source=experience.digest(path),runs=results),indent=2,allow_nan=False))
