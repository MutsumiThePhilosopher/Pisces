"""Prepare causal graph inputs and separate outcome-only training labels."""
import argparse
import json
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import experience,optics,recall_gain,relation,world_fit


def actor(path,config):
    previous,meta = world_fit.load(path)
    if "recall" not in meta or "graph" in meta:
        raise ValueError("start with the same frozen key encoder and recurrent predictor")
    result = relation.World(previous.base,previous.index.c,config)
    result.index.load_state_dict(previous.index.state_dict())
    result.index.requires_grad_(False)
    return result,meta["digest"]


def pad(x,size):
    """Left-pad past contacts only. A rightmost entry is the most recent."""
    count = x["present"].size(1)
    if not 0<count<=size:
        raise ValueError("invalid training history")
    for k in ("past","old","now","age","change","present","separation"):
        u = x[k]
        shape = list(u.shape)
        shape[1] = size
        if k=="separation":
            shape[2] = size
        values = u.new_zeros(shape)
        if k=="separation":
            values[:,-count:,-count:] = u
        else:
            values[:,-count:] = u
        x[k] = values
    return x


def collate(items):
    return {k:torch.cat([item[k] for item in items],0) for k in items[0]}


@torch.inference_mode()
def samples(net,rgb,motor,dt):
    size = net.limit
    target = recall_gain.targets(rgb,size)
    state = net.begin(net.expose(rgb[:,0]))
    horizon = dt.new_full((len(dt),),.12)
    output = []
    for t,action in enumerate(motor.unbind(1)):
        base = net.base.forecast(net.sensory(state),action,horizon)
        if t:
            x = pad(relation.measurements(net.index,state,action,horizon),size)
            n = state.keys.size(1)
            mass = action.new_zeros(len(action),n+1).log_softmax(1)
            prediction = net.merge(base,mass,state)
        else:
            prediction = base
        # No future view above this line. Only the losses and following
        # state are allowed to see a real action's consequences.
        reading,coverage = optics.compare(rgb[:,t],rgb[:,t+1])
        state,feedback = net.learn(state,prediction,reading,coverage,net.expose(rgb[:,t+1]),dt[:,t])
        if t:
            evidence = coverage.amax(-1).sum(1).clamp(1,net.c.evidence)
            scores = feedback.branch_scores.unflatten(1,(n+1,net.c.branches))
            score = torch.logsumexp(scores*evidence[:,None,None]+base.log_prior[:,None],2)
            outcomes = score.new_full((len(score),size+1),-torch.inf)
            outcomes[:,0],outcomes[:,-n:] = score[:,0],score[:,1:]
            x.update(target=target[:,t],scores=outcomes)
            output.append(x)
    return collate(output)


def signature():
    return {k:experience.digest(module.__file__) for k,module in (
        ("generator",sys.modules[__name__]),("relation",relation),("gain",recall_gain),("sensor",optics))}


def prepare(args):
    start = time.monotonic()
    net,source = actor(args.weights,relation.Spec())
    path = args.source
    meta = json.loads((path/"summary.json").read_bytes())
    inputs = []
    for k,record in enumerate(experience.load_series(path)):
        inputs.append(samples(net,*record))
        if k%4==0:
            print(k,round(time.monotonic()-start,3),file=sys.stderr,flush=True)
        if args.groups==k+1:
            break
    data = collate(inputs)
    report = dict(source=experience.digest(path/"summary.json"),parent=source,implementation=signature(),
                  seed=meta["seed"],split=meta["split"],groups=len(inputs),events=len(data["target"]))
    save_file(data,str(args.out),metadata={"info":json.dumps(report)})
    return dict(report,digest=experience.digest(args.out),seconds=time.monotonic()-start)


def read(paths,parent,split):
    batches,manifest = [],[]
    for path in paths:
        with safe_open(path,framework="pt") as f:
            info = json.loads(f.metadata()["info"])
            if (info["parent"]!=parent or info["implementation"]!=signature() or info["split"]!=split
                    or any(m["source"]==info["source"] or m["seed"]==info["seed"] for m in manifest)):
                raise ValueError("wrong generator, model or data split")
            x = {k:f.get_tensor(k) for k in f.keys()}
        batches.append(x)
        manifest.append(dict(source=info["source"],seed=info["seed"],groups=info["groups"],
                             digest=experience.digest(path),events=info["events"]))
    return collate(batches),manifest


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
