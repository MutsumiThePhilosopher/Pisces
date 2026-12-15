"""Train experience addressing by predicting observed results, without page IDs.

The recurrent predictor is fixed. Scores of its future components may be
computed once. Future observations supply losses only. The learner sees the
local camera BEFORE contact and the motor vector, never the subsequent page.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from . import experience,optics,recall,world_fit


@torch.inference_mode()
def components(net,rgb,motor,dt):
    n,t = motor.shape[:2]
    state = net.begin(net.expose(rgb[:,0]))
    queries = []
    raw = []
    for i in range(t):
        before = state.field
        act = motor[:,i]
        queries.append(recall.keyhole(before,act))
        pred = net.forecast(state,act,dt.new_full((n,),.12))
        measurement,weight = optics.compare(rgb[:,i],rgb[:,i+1])
        field = net.expose(rgb[:,i+1])
        base = net.base.forecast(net.sensory(state),act,dt.new_full((n,),.12))
        plain = base.compare(measurement,weight,net.c.evidence)
        state,feedback = net.learn(state,pred,measurement,weight,field,dt[:,i])
        # Scores of the memory components do not depend on their mixing weights.
        # Keep slots in chronological order, left padding to a fixed length.
        cols = dt.new_full((n,net.limit+1),-torch.inf)
        cols[:,0] = plain.score
        if i:
            length = min(net.limit,i)
            cols[:,-length:] = feedback.branch_scores[:,net.c.branches:]
        raw.append(cols)
    return dict(keys=torch.stack(queries,1),cmd=motor,scores=torch.stack(raw,1))


def snapshot(net):
    return dict(implementation=experience.digest(recall.__file__),sensor=experience.digest(optics.__file__),
                spec=asdict(net.index.c),scale=float(net.index.activity_scale.detach()),
                spread=float(net.index.residual.detach()))


def prepare(args):
    start = time.monotonic()
    torch.manual_seed(397)
    base,info = world_fit.load(args.base)
    net = recall.World(base,recall.Spec(side=args.side,size=args.size))
    data,inputs = [],[]
    seen = set()
    for src in args.source:
        path = src/"summary.json"
        meta = json.loads(path.read_text())
        if meta["split"]!=args.split or meta["seed"] in seen:
            raise ValueError("verify split, curriculum seed and source history")
        seen.add(meta["seed"])
        for j,group in enumerate(experience.load_series(src)):
            data.append(components(net,*group))
            if j%4==0:
                print(j,round(time.monotonic()-start,3),file=sys.stderr,flush=True)
            if args.groups and j+1==args.groups:
                break
        inputs.append(dict(source=experience.digest(path),groups=j+1,seed=meta["seed"]))
    result = {key:torch.cat([s[key] for s in data]) for key in data[0]}
    report = dict(**snapshot(net),base=info["digest"],split=args.split,inputs=inputs,
                  examples=len(result["keys"]),steps=int(result["scores"].shape[1]))
    save_file(result,str(args.out),metadata={"info":json.dumps(report)})
    return dict(report,digest=experience.digest(args.out),seconds=time.monotonic()-start)


def read_data(net,base_id,items,split):
    batch,records = [],[]
    sources = set()
    for path in items:
        with safe_open(path,framework="pt") as f:
            meta = json.loads(f.metadata()["info"])
            if meta["base"]!=base_id or meta["split"]!=split or any(
                    meta[k]!=v for k,v in snapshot(net).items()):
                raise ValueError("incompatible components")
            for source in meta["inputs"]:
                if source["source"] in sources:
                    raise ValueError("duplicate input")
                sources.add(source["source"])
            batch.append({k:f.get_tensor(k) for k in ("scores","cmd","keys")})
            records.append(dict(digest=experience.digest(path),sources=meta["inputs"]))
    return {k:torch.cat([b[k] for b in batch]) for k in batch[0]},records


def table(model,x):
    cmd = x["cmd"]
    b,t = cmd.shape[:2]
    n = model.c.size
    ids = torch.arange(t)[:,None]-torch.arange(n,0,-1)[None,:]
    # Disallow the current and future interactions, even during training.
    key = model.encode(x["keys"].flatten(0,1)).unflatten(0,(b,t))
    extended = ids.clamp_min(0)
    old = key[:,extended].flatten(0,1)
    past = cmd[:,extended].flatten(0,1)
    value = model.weights(key.flatten(0,1),cmd.flatten(0,1),old,past).unflatten(0,(b,t))
    valid = torch.cat([torch.ones(t,1,dtype=torch.bool),ids>=0],1)
    return value.masked_fill(~valid,-torch.inf).log_softmax(-1)


def loss(net,x):
    logp = table(net.index,x)
    scores = x["scores"]*net.c.evidence
    # Bounded differences keep the numerical range of the conditional mixture stable.
    relative = scores-scores.amax(-1,keepdim=True)
    surprise = -torch.logsumexp(relative+logp,-1)
    teaching = relative.softmax(-1)
    cross = -(teaching*logp.masked_fill(torch.isneginf(logp),0.)).sum(-1)
    return (surprise[:,1:]+.2*cross[:,1:]).mean()


@torch.no_grad()
def summary(net,x):
    p = table(net.index,x)[:,1:]
    scores = x["scores"][:,1:]
    independent = scores[:,:,1:].isfinite().sum(2)
    flat = torch.where(scores.isfinite(),(-torch.log1p(independent.float()))[:,:,None],-torch.inf)
    def mean(values):
        return round(float(values.mean()),6)
    def score(q):
        return mean(torch.logsumexp(q+scores*net.c.evidence,2)/net.c.evidence)
    use = p.argmax(2)
    optimal = scores.argmax(2)
    return dict(events=use.numel(),best_previous=int((optimal>0).sum()),
                selected_previous=int((use>0).sum()),best_component=int((optimal==use).sum()),
                log_score=score(p),flat=score(flat),recurrent=mean(scores[:,:,0]),ceiling=mean(scores.amax(2)))


def save(net,path,base,practice):
    entry = dict(spec=asdict(net.index.c),code=experience.digest(recall.__file__),
                 params=sum(p.numel() for p in net.index.parameters()))
    data = dict(**world_fit.brief(net.base),recall=entry,practice=practice,parent=base)
    save_file(net.state_dict(),str(path),metadata={"info":json.dumps(data)})
    return dict(data,digest=experience.digest(path))


def train(args):
    start = time.monotonic()
    base,meta = world_fit.load(args.base)
    torch.manual_seed(args.seed)
    net = recall.World(base,recall.Spec(side=args.side,size=args.size))
    weights = net.index
    # These two parameters were used to construct the fixed components.
    weights.activity_scale.requires_grad_(False)
    weights.residual.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in weights.parameters() if p.requires_grad],lr=.003)
    x,inputs = read_data(net,meta["digest"],args.source,"train")
    dev,controls = read_data(net,meta["digest"],args.dev,"dev")
    overlap = lambda xs:{q["source"] for r in xs for q in r["sources"]}
    if overlap(inputs)&overlap(controls):
        raise ValueError("shared validation source")
    before = summary(net,dev)
    history = []
    gen = torch.Generator().manual_seed(args.seed+11)
    for i in range(args.steps):
        indices = torch.randint(len(x["scores"]),(12,),generator=gen)
        opt.param_groups[0]["lr"] = .003*(.15+.85*math.cos(math.pi*.5*i/args.steps)**2)
        opt.zero_grad(set_to_none=True)
        value = loss(net,{k:v[indices] for k,v in x.items()})
        value.backward()
        torch.nn.utils.clip_grad_norm_(weights.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in (0,args.steps-1) or (i+1)%100==0:
            history.append((i+1,round(float(value.detach()),6)))
            print(*history[-1],file=sys.stderr,flush=True)
    after = summary(net,dev)
    info = dict(inputs=inputs,seed=args.seed,steps=args.steps,batch=12,training=experience.digest(__file__),
                objective="predictive mixture with detached outcome responsibilities")
    record = save(net,args.out,meta["digest"],info)
    loaded,_ = world_fit.load(args.out)
    if after!=summary(loaded,dev):
        raise RuntimeError("forecast changed on reload")
    return dict(weights=record,history=history,before=before,after=after,controls=controls,
                practice=summary(net,x),seconds=time.monotonic()-start)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","train"))
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("source",type=Path,nargs="+")
    p.add_argument("--dev",type=Path,nargs="+")
    p.add_argument("--size",type=int,default=8)
    p.add_argument("--side",type=int,default=5)
    p.add_argument("--split",choices=("train","dev"),default="train")
    p.add_argument("--groups",type=int)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--steps",type=int,default=650)
    p.add_argument("--seed",type=int,default=23191)
    args = p.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("do not overwrite records")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    print(json.dumps((prepare if args.mode=="prepare" else train)(args),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
