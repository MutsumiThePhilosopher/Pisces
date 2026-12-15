"""Counterpose an alternative motor request against each observed conditional score.

Negatives are proposals, not labelled impossible outcomes. They carry no
synthetic receipt. Their only target is to discriminate which command actually
preceded the observation. All sensory targets come from the same physical stream.
"""
import argparse
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import experience,optics,recall_gain,relation,relation_data as data


def alternative(command,past):
    """Reflect signed changes when physically valid, otherwise propose a past action."""
    reflected = command.clone()
    reflected[:,[2,3,5,6]] *= -1
    end = command[:,:2]+reflected[:,5:7]
    inside = ((end>=0)&(end<1)).all(1)
    use = inside&(reflected!=command).any(1)
    # Prefer an alternative with similar physical controls but a different position.
    difference = (past-command[:,None]).abs()
    penalty = difference.sum(2)+difference[:,:,2:].sum(2)
    penalty = penalty.masked_fill(difference.sum(2)<1.e-6,torch.inf)
    old = past[torch.arange(len(past),device=past.device),penalty.argmin(1)]
    return torch.where(use[:,None],reflected,old)


def proposal(net,s,a,dt):
    base = net.base.forecast(net.sensory(s),a,dt)
    x = data.pad(relation.measurements(net.index,s,a,dt),net.limit)
    mass = dt.new_zeros(len(a),s.keys.size(1)+1).log_softmax(1)
    return base,x,net.merge(base,mass,s)


def record(net,item,y,w,feedback=None):
    base,x,pred = item
    if feedback is None:
        feedback = pred.compare(y,w,net.c.evidence)
    k = net.c.branches
    raw = feedback.branch_scores.unflatten(1,(-1,k))
    precision = w.amax(-1).sum(1).clamp(1,net.c.evidence)
    score = torch.logsumexp(raw*precision[:,None,None]+base.log_prior[:,None],2)
    pad = score.new_full((len(score),net.limit+1),-torch.inf)
    pad[:,0],pad[:,1-score.size(1):] = score[:,0],score[:,1:]
    x["scores"] = pad
    return x


@torch.inference_mode()
def examples(net,rgb,motor,elapsed):
    dt = elapsed.new_full((len(elapsed),),.12)
    s = net.begin(net.expose(rgb[:,0]))
    target = recall_gain.targets(rgb,net.limit)
    pairs = []
    for step,a in enumerate(motor.unbind(1)):
        if step:
            other = alternative(a,s.commands)
            first,second = proposal(net,s,a,dt),proposal(net,s,other,dt)
            p = first[2]
        else:
            p = net.forecast(s,a,dt)
        y,w = optics.compare(rgb[:,step],rgb[:,step+1])
        s,feedback = net.learn(s,p,y,w,net.expose(rgb[:,step+1]),elapsed[:,step])
        if step:
            x,z = record(net,first,y,w,feedback),record(net,second,y,w)
            row = {k:torch.stack([v,z[k]],1) for k,v in x.items()}
            row.update(target=target[:,step],distinct=(a!=other).any(1))
            pairs.append(row)
    return data.collate(pairs)


def prepare(args):
    start = time.monotonic()
    net,parent = data.actor(args.weights,relation.Spec())
    path = args.source
    meta = json.loads((path/"summary.json").read_bytes())
    batch = []
    for i,inputs in enumerate(experience.load_series(path)):
        batch.append(examples(net,*inputs))
        if i%4==0:
            print(i,round(time.monotonic()-start,2),file=sys.stderr,flush=True)
        if i+1==args.groups:
            break
    tensors = data.collate(batch)
    report = dict(inputs=experience.digest(path/"summary.json"),seed=meta["seed"],
                  split=meta["split"],implementation=data.signature(),contrast=experience.digest(__file__),
                  parent=parent,groups=i+1,events=len(tensors["target"]),different=int(tensors["distinct"].sum()))
    save_file(tensors,str(args.out),metadata={"info":json.dumps(report)})
    return dict(report,digest=experience.digest(args.out),seconds=time.monotonic()-start)


def read(paths,parent,split):
    blocks,manifest = [],[]
    for path in paths:
        with safe_open(path,framework="pt") as f:
            m = json.loads(f.metadata()["info"])
            if (m["parent"]!=parent or m["split"]!=split or m["implementation"]!=data.signature()
                    or m["contrast"]!=experience.digest(__file__) or
                    any(q["source"]==m["inputs"] or q["seed"]==m["seed"] for q in manifest)):
                raise ValueError("inconsistent or duplicated input")
            blocks.append({k:f.get_tensor(k) for k in f.keys()})
        manifest.append(dict(source=m["inputs"],seed=m["seed"],groups=m["groups"],
                             digest=experience.digest(path),events=m["events"]))
    return data.collate(blocks),manifest


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("--groups",type=int)
    args = p.parse_args()
    if args.out.exists() or args.out.is_symlink() or (args.groups is not None and args.groups<=0):
        raise ValueError("use a fresh output and positive group count")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(prepare(args),indent=2,allow_nan=False))
