"""Development only. No second actor. Silence selected paths within a recorded history."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import experience,optics,recall,world_check,world_fit


def score_given(net,state,actions,old,measurements,mode):
    scores = []
    for i in range(actions.size(1)):
        act = actions[:,i]
        dt = act.new_full((len(act),),.12)
        if mode=="without":
            pred = net.base.forecast(net.sensory(state),act,dt)
        elif mode=="displaced":
            pred = net.forecast(replace(state,keys=state.keys.roll(1,1)),act,dt)
        elif mode=="flat":
            prior = net.base.forecast(net.sensory(state),act,dt)
            equal = act.new_zeros((len(act),state.keys.shape[1]+1)).log_softmax(-1)
            pred = (net.merge(prior,equal,state) if hasattr(net,"merge") else
                    net.index.alternatives(prior,equal,recall.compress(state.field,net.index.c.side),state.effects))
        elif mode=="recent":
            pred = net.forecast(replace(state,keys=state.keys[:,-1:],effects=state.effects[:,-1:],
                                        commands=state.commands[:,-1:]),act,dt)
        elif mode=="full":
            pred = net.forecast(state,act,dt)
        else:
            raise ValueError("unknown arm")
        scores.append(torch.stack([pred.compare(x,w,net.c.evidence).score for x,w in measurements],1))
    return torch.stack(scores,2)


def pixel(then,now):
    def normalized(x):
        return F.normalize(x.flatten(2),dim=-1)
    return normalized(then)@normalized(now).transpose(1,2)


def lookup(net,state,goals,actions):
    """Two-stage baseline with exactly the same bounded history as the actor.

    Match old compressed effects to the supplied goal. Select a current contact
    by local appearance alone, without receiving the original visit index.
    """
    b = len(actions)
    if state.effects is None or goals.ndim!=4 or goals.size(0)!=b:
        raise ValueError("expected a memory and a batch of goals")
    effect = recall.compress(goals.flatten(0,1),net.index.c.side).unflatten(0,goals.shape[:2])
    error = torch.cdist(effect.flatten(2),state.effects.flatten(2),p=1)
    which = error.argmin(-1)
    chosen = state.keys[torch.arange(b,device=which.device)[:,None],which]
    views = torch.stack([recall.keyhole(state.field,a) for a in actions.unbind(1)],1)
    present = net.index.encode(views.flatten(0,1)).unflatten(0,actions.shape[:2])
    return pixel(chosen,present),which


def exercise(net,rgb,motor,dt):
    b = len(rgb)
    images = [net.expose(frame) for frame in rgb[:,:7].unbind(1)]
    state = net.begin(images[0])
    for i in range(6):
        pred = net.forecast(state,motor[:,i],dt.new_full((b,),.12))
        x,w = optics.compare(rgb[:,i],rgb[:,i+1])
        state,_ = net.learn(state,pred,x,w,images[i+1],dt[:,i])
    # Score five previously visited appearances. None of the future outcomes
    # of reinspection has been supplied to the evaluator at this point.
    before = motor[:,:5]
    actions = motor[:,6:11]
    observations = [optics.compare(rgb[:,6],rgb[:,t+1]) for t in range(5)]
    early = torch.stack([recall.keyhole(images[i],before[:,i]) for i in range(5)],1)
    later = torch.stack([recall.keyhole(images[6],action) for action in actions.unbind(1)],1)
    positions = -(before[:,:,None,:2]-actions[:,None,:,:2]).square().sum(-1)
    scores = dict(position=positions,pixel=pixel(early,later))
    first = net.index.encode(early.flatten(0,1)).unflatten(0,(b,5))
    latest = net.index.encode(later.flatten(0,1)).unflatten(0,(b,5))
    scores["key"] = pixel(first,latest)
    scores["retrieved"],_ = lookup(net,state,torch.stack(images[1:6],1),actions)
    for mode in ("full","without","displaced","flat","recent"):
        scores[mode] = score_given(net,state,actions,before,observations,mode)
    # Grading only. Compare body pixels from real receipts after all predictions.
    current = rgb[:,6,20:90].float()
    body = rgb[:,1:6,20:90].float()
    outcomes = rgb[:,7:12,20:90].float()
    dist = (body[:,:,None]-outcomes[:,None]).abs().mean((-1,-2,-3))
    match = dist.argmin(2)
    smallest = dist.sort(2).values
    distinguish = (smallest[:,:,0]<.2)&(smallest[:,:,1]>1)
    different = (body-current[:,None]).abs().mean((-1,-2,-3))>1
    quality = distinguish&different
    moved = positions.argmax(2)!=match
    stats = dict(valid=quality,moved=moved,exact=smallest[:,:,0]<.2,different=different)
    fields = {}
    for key,value in scores.items():
        choose = value.argmax(2)
        fields[key] = choose==match
    return stats,fields,net.footprint(state)//b


@torch.inference_mode()
def test(net,path):
    axes,records = [],[]
    for cases in experience.load_series(path):
        stats,arms,cost = exercise(net,*cases)
        axes.append(stats)
        records.append(arms)
    meta = {k:torch.cat([row[k] for row in axes]) for k in axes[0]}
    result = {k:torch.cat([row[k] for row in records]) for k in records[0]}
    valid,moved = meta["valid"],meta["moved"]
    def report(which):
        return dict(n=int(which.sum()),**{k:int((v&which).sum()) for k,v in result.items()})
    return dict(history_bytes=cost,episodes=len(valid),questions=valid.numel(),
                exact=int(meta["exact"].sum()),different=int(meta["different"].sum()),
                all=report(valid),moved=report(valid&moved),stayed=report(valid&~moved))


@torch.inference_mode()
def retained(net,data):
    entries = []
    for rgb,cmd,dt in experience.load_series(data):
        view = net.expose(rgb.flatten(0,1)).unflatten(0,rgb.shape[:2])
        event,quality = zip(*(optics.compare(rgb[:,i],rgb[:,i+1]) for i in range(cmd.size(1))))
        data = dict(view=view,motor=cmd,dt=dt,reading=torch.stack(event,1),mask=torch.stack(quality,1))
        state = net.begin(view[:,0])
        horizon = dt.new_full((len(dt),),.08)
        result = {k:[] for k in ("actual","opposite","average","surprise")}
        for i,action in enumerate(cmd.unbind(1)):
            actual = net.forecast(state,action,horizon)
            rival = net.forecast(state,world_check.reverse(action),horizon)
            state,comparison = net.learn(state,actual,event[i],quality[i],view[:,i+1],dt[:,i])
            result["average"].append(actual.mean())
            result["actual"].append(comparison.score)
            result["opposite"].append(rival.compare(event[i],quality[i],net.c.evidence).score)
            result["surprise"].append(comparison.information)
        entries.append(dict(data,**{k:torch.stack(v,1) for k,v in result.items()}))
    return world_check.report({k:torch.cat([row[k] for row in entries]) for k in entries[0]})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("weights",type=Path,nargs="+")
    parser.add_argument("--retain",action="store_true")
    args = parser.parse_args()
    if json.loads((args.path/"summary.json").read_bytes())["split"]!="dev":
        raise ValueError("needs separate development material")
    torch.set_num_threads(1)
    measured = []
    for item in args.weights:
        start = time.monotonic()
        actor,details = world_fit.load(item)
        outcome = (retained if args.retain else test)(actor,args.path)
        measured.append(dict(model=details["digest"],summary=outcome,seconds=time.monotonic()-start))
    print(json.dumps(dict(data=experience.digest(args.path/"summary.json"),
                          result=measured),indent=2,allow_nan=False))
