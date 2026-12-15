"""Fit and publish the same read used by the living cursor.

All support is sliced on delivery, not capture. The training projection is
built independently of the later contexts. The latter can grow after each
observation but cannot update the parameters.
"""
from dataclasses import asdict,dataclass
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save,load_file

from . import (experience_follow as f, experience_outlook as base, experience_meaning as em,
               resident_cursor as rc)
from .conjecture import canonical,digest


@dataclass
class Window:
    memory: base.Memory
    links: f.Bank
    payloads: dict
    through: int
    ancestry: dict
    width: int
    bounds: dict
    omitted: tuple

    def indices(self,start,stop,active=None):
        return [i for i,r in enumerate(self.links.links)
                if (active is None or bool(r.operation)==active)
                and start<=self.bounds[r.after][0]<=self.bounds[r.after][1]<=stop]


def build(trace,actions,sequence,through):
    sources = {s["uid"]:s for s in sequence.ancestry}
    ctx = sequence.context
    loc = {k:i for i,k in enumerate(ctx.ids)}
    origins = {k:s["payload"] for k,s in sources.items()}
    rows,omitted,bounds = [],[],{}
    for (p,q),key in zip(sequence.pairs,sequence.query,strict=True):
        start = int(ctx.arrived[loc[p]])
        arrived = int(ctx.arrived[loc[q]])
        bounds[q] = (sources[p]["seq"],sources[q]["seq"])
        rows.append((f.Link(p,q,None,start,arrived,None),key))
    for e,key in zip(actions.evidence,actions.inputs,strict=True):
        p,q = e["source"],e["uid"]
        origins[q] = e["receipt"]
        if not p:
            # A missing pre-action observation has no measurable displacement.
            omitted.append(q)
            continue
        if origins[p]!=e["observation"]:
            raise ValueError("pre-action observation changed")
        receipt = trace.index[q]
        actor = trace.index[e["effect"]]
        if (receipt["payload"]!=e["receipt"] or receipt["value"]["order"]!=actor["uid"]
                or e["arrived"]!=receipt["when"] or e["end"]!=receipt["seq"]
                or not sources[p]["seq"]<e["before"]<actor["seq"]<e["end"]
                or not torch.equal(ctx.queries[loc[q]],key)):
            raise ValueError("different proposal or receipt")
        cost = f.elapsed(actor["when"],receipt["when"],receipt["value"])
        rows.append((f.Link(p,q,e["operation"],e["when"],e["arrived"],cost),key))
        bounds[q] = (e["before"],e["end"])
    if (not rows or set(origins)!=set(ctx.ids) or max(s["seq"] for s in sources.values())>through
            or any(b>a or a>through for b,a in bounds.values())
            or any(e["end"]>through for e in actions.evidence)):
        raise ValueError("invalid prefix")
    links,query = zip(*sorted(rows,key=lambda row:row[0].available))
    bank = f.Bank.gather(ctx,links,torch.stack(query))
    return Window(ctx,bank,origins,through,actions.ancestry,actions.latent_size,bounds,tuple(omitted))


def learn(window,steps=72):
    if window.through!=window.ancestry["base_through"]:
        raise ValueError("learning requires only the training prefix")
    bank = window.links
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(840)
        head = f.Transition(window.width)
    features = head.features(bank.x,bank.before,bank.started,bank)
    head.scale(bank,features)
    ok = features[1].any(-1)
    opt = torch.optim.AdamW(head.parameters(),lr=.012,weight_decay=.02)
    curve = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = head(features,bank.before,bank)
        loss = head.objective(pred,bank,ok)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        if not step or step==steps-1:
            curve.append((float(loss.detach()),float(grad)))
        opt.step()
    return head.eval().requires_grad_(False),dict(steps=steps,first=curve[0],last=curve[-1],
                  usable=int(ok.sum()),timed=int(bank.timed.sum()),unsupported=len(window.omitted))


def write(path,tensors,meta):
    if path.parent.is_symlink() or path.parent.stat().st_mode&0o077:
        raise PermissionError("requires private storage")
    payload = dict(tensors,metadata=torch.tensor(list(canonical(meta).encode()),dtype=torch.uint8))
    fd = os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,"wb") as fp:
        fp.write(save({k:t.contiguous() for k,t in payload.items()}))
        fp.flush()
        os.fsync(fp.fileno())
    return rc.checked(path)


def freeze(path,head,window,training):
    if window.through!=window.ancestry["base_through"]:
        raise ValueError("later experience cannot seal a training result")
    info = dict(format=f.FORMAT,implementation=f.implementation(),width=window.width,
                ancestry=window.ancestry,through=window.through,
                training=training,prefix=window.links.identity(),count=len(window.links.links))
    return write(path,head.state_dict(),info)


def restore(path,seal):
    rc.checked(path,seal)
    state = load_file(str(path))
    info = json.loads(state.pop("metadata").numpy().tobytes())
    if (info["format"]!=f.FORMAT or info["implementation"]!=f.implementation()
            or info["ancestry"]["target"]!=em.TARGET
            or info["through"]!=info["ancestry"]["base_through"]
            or not all(v.isfinite().all() for v in state.values())):
        raise ValueError("transition implementation or basis changed")
    head = f.Transition(info["width"])
    head.load_state_dict(state,strict=True)
    if not (head.variance>0 and (head.spread>0).all() and (head.duration_scale>0).all()):
        raise ValueError("corrupt transition normalizers")
    return head.eval().requires_grad_(False),info


def package(path,fit,seal,training,subsequent):
    head,info = restore(fit,seal)
    ctx,bank = subsequent.memory,subsequent.links
    if (training.links.identity()!=info["prefix"] or info["ancestry"]!=subsequent.ancestry
            or subsequent.through<training.through
            or bank.links[:info["count"]]!=training.links.links
            or any(subsequent.payloads.get(k)!=v for k,v in training.payloads.items())):
        raise ValueError("publication changed training sources")
    state = dict(info,weights=seal,fit=fit.name,support=ctx.ids,payloads=subsequent.payloads,
                 operations=sorted({r.operation for r in training.links.links if r.operation}),
                 transitions=[asdict(r) for r in bank.links],last=subsequent.through,bank=bank.identity())
    # Keys are the frozen pre-action read. The measured panorama after a
    # period of inaction has its own key, belonging to the next observation.
    seal = write(path,dict(inputs=ctx.queries,observed=ctx.values,
                          arrived=ctx.arrived,queries=bank.x),state)
    return dict(name=path.name,seal=seal,format=f.FORMAT,grade="trial")


def unpack(meta,raw,initial,width):
    links = tuple(f.Link(**dict(v,cost=tuple(v["cost"]) if v["cost"] is not None else None))
                  for v in meta["transitions"])
    bank = f.Bank.gather(initial,links,raw["queries"])
    if (bank.identity()!=meta["bank"] or bank.x.size(1)!=initial.queries.size(1)
            or len(links)<meta["count"]
            or not all(bool(q[3*width])==bool(r.operation) for q,r in zip(bank.x,links))):
        raise ValueError("invalid witnessed transition binding")
    return bank


@torch.no_grad()
def assessment(head,training,window,start,stop):
    """One chronological pass. Score real acts separately from inaction.

    This is historical replay. It does not promote a release or stand in for
    previously unseen actions. Future support cannot affect a single query.
    """
    if (start<=training.through or stop>window.through or start>stop
            or training.ancestry!=window.ancestry):
        raise ValueError("invalid comparison period")
    bank = window.links
    ids = window.indices(start,stop)
    if not ids:
        return dict(n=0)
    new = bank.subset(ids)
    rows = []
    for i,r in enumerate(new.links):
        past = (bank.arrived<r.start).nonzero().flatten().tolist()
        if not past:
            raise ValueError("missing historical support")
        history = bank.subset(past)
        features = head.features(new.x[i:i+1],new.before[i:i+1],new.started[i:i+1],history)
        pred = head(features,new.before[i:i+1],history)
        same = [j for j,s in enumerate(history.links) if bool(s.operation)==bool(r.operation)]
        family = [j for j in same if history.links[j].operation==r.operation]
        if not same or not family:
            raise ValueError("missing relevant baseline")
        z = history.after
        candidates = dict(learned=pred.value[0],current=new.before[i],last=z[same[-1]],
                          recent16=z[same[-16:]].mean(0),same16=z[family[-16:]].mean(0))
        losses = {k:float((v-new.after[i]).square().sum()/head.variance) for k,v in candidates.items()}
        timed = [j for j in family if history.timed[j]]
        delay = {}
        if timed and new.timed[i] and pred.timed.any():
            for key,value in dict(learned=pred.time[0],
                                  previous16=history.cost[timed[-16:]].median(0).values).items():
                delay[key] = (value-new.cost[i]).abs().tolist()
        rows.append(dict(seq=window.bounds[r.after][1],active=bool(r.operation),
                        losses=losses,cost_absolute=delay))
    result = dict(n=len(rows),omitted=len(window.omitted),rows=rows)
    for key,active in (("action",True),("passive",False)):
        items = [v for v in rows if v["active"]==active]
        if not items:
            continue
        timed = [v["cost_absolute"] for v in items if v["cost_absolute"]]
        result[key] = dict(n=len(items),timed=len(timed),
            scores={k:sum(r["losses"][k] for r in items)/len(items) for k in items[0]["losses"]},
            cost={k:torch.tensor([v[k] for v in timed]).mean(0).tolist()
                  for k in (timed[0] if timed else {})})
    return result
