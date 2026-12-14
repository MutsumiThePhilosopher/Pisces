"""Development diagnostics only. No annotations or program identities during roll-out."""
import argparse
import json
from pathlib import Path
import time

import torch

from . import world_fit,experience


def reverse(a):
    a = a.clone()
    a[...,2:4] *= -1
    return a


def robust_y(y,w):
    """A *diagnostic* for previously effective vertical controls, calculated from images."""
    mask = w[...,2]>.50
    shift = torch.where(mask,y[...,2],torch.nan).nanmedian(-1).values.nan_to_num()
    return torch.where((mask.sum(-1)>=6)&(shift.abs()>=.08),shift,0.)


def scalar(x):
    return round(float(x),6)


def report(x):
    y,w,a = x["reading"],x["mask"],x["motor"]
    movement = robust_y(y,w)
    vertical = a[...,3]!=0
    usable = vertical & movement.ne(0)
    last = torch.zeros_like(movement[:,0])
    prior = []
    for i in range(a.shape[1]):
        prior.append(last)
        sign = movement[:,i].sign()*a[:,i,3].sign()
        last = torch.where(usable[:,i],sign,last)
    prior = torch.stack(prior,1)
    known = prior!=0
    tested = usable&known
    def fraction(hit,rows):
        return [int((hit&rows).sum()),int(rows.sum())]
    changed = y[...,0].mean(-1)>.04
    activity = y[...,0]
    response = x["average"]
    brier = (response[...,0]-activity).square().mean(-1)
    flow = (response[...,1:3]-y[...,1:3]).abs()*w[...,1:3]
    expected = response[...,2]
    spatial = response[...,0]
    avg_motion = (expected*spatial).sum(-1)/spatial.sum(-1).clamp_min(1.e-6)
    previous = prior*movement*a[...,3]
    mask = activity>.5
    top = (spatial>=.5)
    pixels = dict(active=int(mask.sum()),proposed=int(top.sum()),both=int((top&mask).sum()),
                  total=mask.numel())
    log_odds = x["actual"]-x["opposite"]
    aligned = log_odds>0
    fields = dict(count=activity.shape[0],observations=changed.numel(),
                  composite=scalar(x["actual"].mean()),belief_update=scalar(x["surprise"].mean()),
                  brier=scalar(brier.mean()),still_brier=scalar(activity.square().mean()),
                  changed_brier=scalar(brier[changed].mean()),static_brier=scalar(brier[~changed].mean()),
                  mae=scalar(flow.sum()/w[...,1:3].sum()),coverage=scalar(w[...,1].mean()),
                  static_mae=scalar((y[...,1:3].abs()*w[...,1:3]).sum()/w[...,1:3].sum()),
                  changes=int(changed.sum()),detection=pixels,
                  y_first=fraction(aligned,usable&~known),y_later=fraction(aligned,tested),
                  all_vertical=fraction(aligned,vertical),last_effective=fraction(previous>0,tested),
                  direct_y=fraction(avg_motion*movement>0,tested),
                  delta_mean=scalar(log_odds[tested].mean()))
    return fields


@torch.inference_mode()
def evaluate(net,data,arm="full",batch=12):
    if arm not in ("full","current","swapped","flat","fixed"):
        raise ValueError("unknown comparison")
    entries = []
    for begin in range(0,len(data["motor"]),batch):
        rows = {k:v[begin:begin+batch] for k,v in data.items()}
        view,motor = rows["view"],rows["motor"]
        horizon = view.new_full((len(motor),),.08)
        memory = net.begin(view[:,0])
        result = {k:[] for k in ("actual","opposite","average","surprise")}
        for t in range(motor.shape[1]):
            if arm=="current":
                memory = net.begin(view[:,t])
            if arm=="flat":
                memory.belief.fill_(-torch.tensor(float(net.c.branches)).log())
            real = net.forecast(memory,motor[:,t],horizon)
            other = net.forecast(memory,reverse(motor[:,t]),horizon)
            reading,mask = rows["reading"][:,t],rows["mask"][:,t]
            result["average"].append(real.mean())
            for tag,p in zip(["actual","opposite"],[real,other]):
                update = p.compare(reading,mask,net.c.evidence)
                result[tag].append(update.score)
                if tag=="actual":
                    result["surprise"].append(update.information)
            recorded = other if arm=="swapped" else real
            memory,_ = net.learn(memory,recorded,reading,mask,view[:,t+1],rows["dt"][:,t],write=arm!="fixed")
        entries.append({k:torch.stack(v,1) for k,v in result.items()})
    return {k:torch.cat([s[k] for s in entries]) for k in entries[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("data",nargs="+",type=Path)
    p.add_argument("--arms",nargs="+",default=["full","current","swapped","flat","fixed"])
    args = p.parse_args()
    started = time.monotonic()
    torch.set_num_threads(2)
    agent,meta = world_fit.load(args.model)
    data,records = experience.read(args.data,"dev")
    store = {}
    for arm in args.arms:
        store[arm] = report(dict(data,**evaluate(agent,data,arm)))
    result = dict(weights=meta["digest"],source=experience.digest(__file__),test=records,arms=store,
                  elapsed=time.monotonic()-started)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
