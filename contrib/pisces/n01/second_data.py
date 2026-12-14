"""Synchronize full screen recordings with withheld, delayed observations."""
from dataclasses import dataclass
import hashlib
import json

import numpy as np
from PIL import Image
import torch

from . import second,sight,sight_data
from .file_cell import Choice,matches


@dataclass
class Sequence:
    desk: sight_data.Batch
    elapsed: torch.Tensor
    later: torch.Tensor
    extra: torch.Tensor
    timing: dict


def fresh(x):
    return sight.retina(x,x)[0:1]


def load(root,split):
    desk = sight_data.load(root,split)
    rows = json.loads((root/"results.json").read_bytes())["rows"]
    delayed = []
    bounds = []
    for i,row in enumerate(rows):
        bounds.append(row["early"]+row["delayed"])
        with Image.open(root/str(i)/"4.png") as im:
            if im.mode!="RGB" or hashlib.sha256(im.tobytes()).hexdigest()!=row["later"]:
                raise ValueError("fresh image mismatch")
            delayed.append(fresh(np.asarray(im)))
    stamp = torch.tensor(bounds,dtype=torch.float64)
    if (stamp.shape!=(len(rows),4) or not stamp.isfinite().all() or stamp.min()<0
            or ((stamp[:,1:]-stamp[:,:-1])<0).any()):
        raise ValueError("delayed view must follow observation")
    duration = stamp[:,2]-stamp[:,0]
    def stats(x):
        return [float(x.min()),float(x.median()),float(x.max())]
    timing = dict(seconds=stats(duration),early_capture=stats(stamp[:,1]-stamp[:,0]),
                  delayed_capture=stats(stamp[:,3]-stamp[:,2]))
    return Sequence(desk,stamp[:,0].float().repeat_interleave(2),
                    torch.stack(delayed).repeat_interleave(2,0),duration,timing)


def successes(output,labels):
    return matches(output,labels).view(-1,2,4).all(1)[:,-1]


def estimate(values,labels,seed=1209):
    """Paired bootstrap on title means, with all 12 operations kept together."""
    if values.ndim!=1 or len(values)!=len(labels):
        raise ValueError("one evaluation per actual trial")
    ids = torch.tensor(labels)
    means = torch.stack([values[ids==k].double().mean() for k in ids.unique()])
    n = len(means)
    rng = torch.Generator().manual_seed(seed)
    sample = means[torch.randint(n,(4096,n),generator=rng)].mean(1)
    return dict(titles=n,delta=float(means.mean()),per_title=means.tolist(),
                interval=sample.quantile(torch.tensor([.025,.975],dtype=torch.double)).tolist())


def strongest(values,n):
    # One deterministic permutation independent of filenames and eligibility
    # cancels order bias when a baseline has exact ties.
    g = torch.Generator().manual_seed(171983)
    order = torch.randperm(len(values),generator=g)
    ranked = order[torch.argsort(values[order],descending=True,stable=True)]
    chosen = torch.zeros_like(values,dtype=torch.bool)
    chosen[ranked[:n]] = True
    return chosen


@torch.no_grad()
def forecast(net,data):
    a,b,pref = data.desk.signals()
    old = net.initial(a)
    glance = net.early(old,b,data.elapsed)
    gains = net.risk(glance.features)[::2]
    now = net.decide(glance.current,pref)
    then = net.decide(net.freshen(old,data.later),pref)
    return now,then,gains,glance.features[::2]


@torch.no_grad()
def compare(net,data,baseline=None):
    desk = data.desk
    now,then,gains,x = forecast(net,data)
    requests = gains>second.PRICE
    n = len(gains)
    count = int(requests.sum())
    early = successes(now,desk.truth)
    fresh_ok = successes(then,desk.truth)
    benefit = fresh_ok.float()-early.float()
    # Expected joint correctness of exact-budget random selection, not one draw.
    random_ok = early.float()+benefit*(count/n)
    outcomes = {}
    raw = {}
    labels = [c[0] for c in desk.clusters[::2]]
    plans = dict(learned=requests,never=torch.zeros_like(requests),always=torch.ones_like(requests),
                 earliest=strongest(-data.elapsed[::2],count),entropy=strongest(x[:,1],count),
                 without_memory=None,oracle=benefit>0)
    for name,mask in plans.items():
        if mask is None:
            a,b,p = desk.signals()
            old = torch.zeros(len(p),net.core.c.width)
            other = net.early(old,b,data.elapsed)
            mask = net.risk(other.features)[::2]>second.PRICE
            output = second.votes(net.decide(other.current,p),
                                  net.decide(net.freshen(old,data.later),p),mask.repeat_interleave(2))
        else:
            output = second.votes(now,then,mask.repeat_interleave(2))
        raw[name] = successes(output,desk.truth).float()-mask.float()*second.PRICE
        metrics = sight_data.score(output,desk)
        k = int(mask.sum())
        metrics.update(requests=k,price=second.PRICE,utility=float(raw[name].mean()),
                       requested_delay=float(data.extra[mask].sum()),
                       repairs=int((mask&(benefit>0)).sum()) if name!="without_memory" else None,
                       harms=int((mask&(benefit<0)).sum()) if name!="without_memory" else None)
        outcomes[name] = metrics
    raw["random"] = random_ok-second.PRICE*count/n
    if baseline is not None:
        pred = baseline(*desk.signals())
        outcomes["original"] = sight_data.score(pred,desk)
        raw["original"] = successes(pred,desk.truth).float()
    intervals = {name:estimate(raw["learned"]-v,labels) for name,v in raw.items() if name!="learned"}
    fee = {}
    for c in (0.,second.PRICE,.25):
        use = gains>c
        utility = early.float()+use.float()*(benefit-c)
        fee[str(c)] = dict(reviews=int(use.sum()),net=float(utility.mean()),
            versus_random=float(utility.mean()-early.float().mean()-use.float().mean()*(benefit.mean()-c)),
            expected_delay=float(data.extra[use].sum()))
    cases = {}
    for label in ("paste","typing","pause"):
        take = torch.tensor([g[-1]==label for g in desk.clusters[::2]])
        cases[label] = dict(n=int(take.sum()),requested=int(requests[take].sum()),
                            can_help=int((benefit[take]>0).sum()),can_harm=int((benefit[take]<0).sum()),
                            repaired=int((requests[take]&(benefit[take]>0)).sum()))
    return dict(scenarios=outcomes,random=dict(expected_joint=float(random_ok.sum()),
                utility=float(raw["random"].mean()),count=count),paired=intervals,
                by_event=cases,price_sweep=fee,mse=float((gains-benefit).square().mean()),
                n=n,missed=int(((~requests)&(benefit>0)).sum()))
