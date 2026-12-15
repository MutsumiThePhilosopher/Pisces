"""Temporal training views of the same resident posterior used in daily life."""
from bisect import bisect_left
from contextlib import closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sqlite3
import time

import torch

from . import (activities as a,av_dynamics,episode_code,experience_fit as fit,experience_meaning as meaning,
               experience_outlook as outlook,experience_rows as rows,resident_cursor)
from .actual_trace import Trace
from .conjecture import canonical,digest


def read(root):
    return sqlite3.connect((root/"control.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)


@dataclass(frozen=True)
class Pair:
    turn: dict
    actor: dict
    receipt: dict
    meta: dict
    scene: outlook.Scene|None


def pairs(db,trace,through):
    """Use the actual proposal's arguments, but the state only up to its read."""
    if through>trace.header["through"]:
        raise ValueError("receipt outside historical prefix")
    seen = list(outlook.fields(db,through))
    starts = [s.seq for s in seen]
    for meta,view in meaning.projections(db,through):
        receipt = trace.index[meta["uid"]]
        if (receipt["seq"]!=meta["seq"] or receipt["payload"]!=meta["payload"]
                or receipt["source"]!=a.REPORT):
            raise ValueError("receipt binding mismatch")
        value = receipt["value"]
        actor = trace.index[value["order"]]
        turn = trace.index[actor["value"]["turn"]]
        if (actor["source"]!=a.ACTOR or turn["kind"]!="started"
                or actor["value"]["request"]["tool"]!=value["tool"]
                or not turn["seq"]<actor["seq"]<receipt["seq"]
                or not value.get("actual_start")
                or not turn["when"]<=actor["when"]<=value["actual_start"]<=value["actual_end"]
                or not turn["when"]<meta["captured"]*1.e6):
            raise ValueError("invalid action chronology")
        j = bisect_left(starts,turn["seq"])-1
        scene = seen[j] if j>=0 else None
        yield Pair(turn,actor,receipt,meta,scene)


def before(root,trace,through):
    with closing(read(root)) as db:
        db.execute("BEGIN")
        return [pair.scene.uid for pair in pairs(db,trace,through) if pair.scene is not None]


def label(directory,meta,revision,device):
    target = dict(meta,revision=revision,target=meaning.TARGET,device=device)
    return meaning.verified(directory/(meaning.versioned(target)+".safetensors"),target)


@dataclass
class Dataset:
    evidence: list
    inputs: torch.Tensor
    targets: torch.Tensor
    preceding: dict
    latent_size: int
    ancestry: dict

    def take(self,indices):
        return Dataset([self.evidence[i] for i in indices],self.inputs[indices],self.targets[indices],
                       self.preceding,self.latent_size,self.ancestry)

    def span(self,first,last):
        return self.take([i for i,r in enumerate(self.evidence)
                          if r["before"]>=first and r["end"]<=last])


@torch.inference_mode()
def prepare(root,trace,activations,weights,directory,through,device="cuda",*,comparison=True):
    model,meta,version = fit.restore(weights)
    resident_cursor.prefix(trace,meta)
    events,x = rows.examples(trace,activations,limit=through)
    times = [e.seq for e in events]
    if meta.get("episodic"):
        x = model.contextualise(events,x)
    state = fit.evolve(model,x)
    index = {e.uid:e for e in events}
    inputs,targets,records,prior = [],[],[],{}
    with closing(read(root)) as db:
        db.execute("BEGIN")
        stream = list(pairs(db,trace,through))
        for p in stream:
            i = bisect_left(times,p.turn["seq"])-1
            actor = index[p.actor["uid"]]
            if i<0 or actor.pending:
                raise ValueError("missing posterior or overlapping effect")
            # The authored proposal and the eventual receipt remain outside
            # the state. Only the proposed physical parameters condition it.
            v = state.take(slice(i,i+1))
            inputs.append(outlook.inputs(v,actor.alternative(),p.scene,p.turn["when"]))
            targets.append(label(directory,p.meta,trace.header["revision"],device))
            records.append(dict(uid=p.meta["uid"],view=p.meta["view"],receipt=p.meta["payload"],
                turn=p.turn["uid"],before=p.turn["seq"],state=times[i],effect=p.actor["uid"],
                activity=actor.activity,operation=actor.command,end=p.meta["seq"],
                source=p.scene.uid if p.scene else None,observation=p.scene.payload if p.scene else None,
                when=p.turn["when"],arrived=p.receipt["when"],
                elapsed=round(p.meta["captured"]-p.turn["when"]/1.e6,3)))
        if comparison:
            only = {p.scene.uid for p in stream if p.scene}
            for m,_ in meaning.scenes(db,through,only):
                prior[m["uid"]] = label(directory,m,trace.header["revision"],device)
    ancestry = dict(version=version,backbone=trace.header["revision"],world=trace.header["world"],
                    base_through=meta["through"],target=meaning.TARGET,device=device)
    return Dataset(records,torch.stack(inputs),torch.stack(targets),prior,model.c.width,ancestry)


def times(records,key):
    return torch.tensor([r[key] for r in records],dtype=torch.long)


def memory(data):
    store = outlook.Memory(torch.empty(0,data.inputs.size(1)),torch.empty(0,dtype=torch.long),
                           torch.empty(0,data.targets.size(1)),[])
    for record,x,y in zip(data.evidence,data.inputs,data.targets,strict=True):
        uid = record["source"]
        if uid:
            store = store.appended(uid,outlook.null_intervention(x,data.latent_size),
                                   record["when"],data.preceding[uid])
        store = store.appended(record["uid"],x,record["arrived"],y)
    return store


@dataclass
class Sequence:
    context: outlook.Memory
    query: torch.Tensor
    when: torch.Tensor
    future: torch.Tensor
    ancestry: list
    pairs: tuple = ()


def continuous(root,trace,activations,weights,directory,train,through):
    if through!=train.ancestry['base_through']:
        raise ValueError('training interval mismatch')
    return observations(root,trace,activations,weights,directory,train,through)


@torch.no_grad()
def observations(root,trace,activations,weights,directory,train,through):
    """All available training scenes, including intervals without actions.

    A transition is eligible only after its first state arrived, with a
    subsequent frame from that stream, with no issuance or result in the
    interval. Each measured key joins memory at its actual availability.
    """
    model,meta,version = fit.restore(weights)
    if (version!=train.ancestry["version"] or through>trace.header["through"]
            or any(e["end"]>through for e in train.evidence)):
        raise ValueError("observation prefix mismatch")
    events,x = rows.examples(trace,activations,limit=through)
    times = [e.seq for e in events]
    edges = [e.seq for e in events if e.role in (a.ACTOR,a.REPORT)]
    if meta.get("episodic"):
        x = model.contextualise(events,x)
    state = fit.evolve(model,x)
    with closing(read(root)) as db:
        db.execute("BEGIN")
        fields = list(outlook.fields(db,through))
        frames = {m["uid"]:m for m,_ in meaning.scenes(db,through)}
    cache = []
    report = list(train.evidence)
    history = []
    for scene in fields:
        m = frames[scene.uid]
        if m["seq"]!=scene.seq or m["payload"]!=scene.payload:
            raise ValueError("unbound observation")
        j = bisect_left(times,scene.seq)-1
        if j<0 or times[j]>=scene.seq:
            raise ValueError("missing observation prefix")
        key = outlook.inputs(state.take(slice(j,j+1)),outlook.es.action(),scene,scene.arrived)
        y = label(directory,m,trace.header["revision"],train.ancestry["device"])
        cache.append((scene.arrived,scene.uid,key,y))
        history.append(dict(uid=scene.uid,payload=scene.payload,seq=scene.seq,view=m["view"]))
    rows_seen = cache+[(e["arrived"],e["uid"],q,y)
                        for e,q,y in zip(report,train.inputs,train.targets,strict=True)]
    delivered,uids,keys,values = zip(*sorted(rows_seen,key=lambda p:p[0]))
    store = outlook.Memory(torch.stack(keys),torch.tensor(delivered),torch.stack(values),list(uids))
    valid = [i for i,(p,n) in enumerate(zip(fields,fields[1:]))
             if p.stream==n.stream and p.arrived/1.e6<n.captured
             and 0<n.captured-p.captured<=av_dynamics.MAX_GAP
             and bisect_left(edges,p.seq)==bisect_left(edges,n.seq)
             and not events[bisect_left(times,p.seq)-1].pending]
    if not valid:
        raise ValueError("no covered passive interval")
    return Sequence(store,torch.stack([cache[i][2] for i in valid]),
                    torch.tensor([cache[i][0] for i in valid]),
                    torch.stack([cache[i+1][3] for i in valid]),history,
                    tuple((fields[i].uid,fields[i+1].uid) for i in valid))


def learn(data,sequence=None):
    # Train on the same chronological prefix the future reader can see.
    # No current result, even from the same activity, is its own input.
    torch.manual_seed(1)
    head = outlook.Outlook(data.latent_size)
    x,y = data.inputs.clone(),data.targets.clone()
    when,arrived = times(data.evidence,"when"),times(data.evidence,"arrived")
    if (when>=arrived).any() or (when[1:]<=arrived[:-1]).any():
        raise ValueError("overlap in training timeline")
    context = sequence.context if sequence else memory(data)
    goal_variance = (y-y.mean(0)).square().sum(1).mean()
    if sequence:
        x = torch.cat((x,sequence.query))
        when = torch.cat((when,sequence.when))
        y = torch.cat((y,sequence.future))
    head.initialise(x,y,when,context)
    head.variance.copy_(goal_variance.clamp_min(1.e-6))
    trainer = torch.optim.AdamW(head.parameters(),lr=.012,weight_decay=.01)
    losses = []
    for step in range(61):
        pred,_ = context.read(head,x[1:],when[1:])
        loss = (pred-y[1:]).square().sum(1).mean()/head.variance
        if step%10==0:
            losses.append(float(loss.detach()))
        if step==60:
            break
        trainer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        trainer.step()
    head.eval().requires_grad_(False)
    return head,losses


@torch.no_grad()
def report(head,train,segment,prefix,sequence=None):
    if not len(segment.evidence):
        return None
    if not (max(e["end"] for e in train.evidence)<min(e["before"] for e in segment.evidence)
            and not {z["activity"] for z in train.evidence}&{z["activity"] for z in segment.evidence}):
        raise ValueError("test interval not independent")
    if prefix.evidence[-1]["end"]>=segment.evidence[0]["before"]:
        raise ValueError("overlapping memory")
    x,y = segment.inputs,segment.targets
    when = times(segment.evidence,"when")
    q,z = prefix.inputs,prefix.targets
    rows_seen = list(prefix.evidence)
    context = support(prefix,sequence)
    learned,initial,simple,similar,latest,wide,recent = [],[],[],[],[],[],[]
    train_seen = {s["view"] for s in train.evidence}
    if sequence:
        train_seen.update(s["view"] for s in sequence.ancestry)
    changing,seen = [],set()
    elapsed = 0.
    for i,r in enumerate(segment.evidence):
        # Expand memory after scoring each return. No parameter updates.
        now = when[i:i+1]
        arrived = times(rows_seen,"arrived")
        if (arrived>=now).any():
            raise ValueError("unsettled support")
        t0 = time.monotonic()
        if r["source"]:
            context = context.appended(r["source"],outlook.null_intervention(x[i],head.width),
                                       r["when"],segment.preceding[r["source"]])
        pred,_ = context.read(head,x[i:i+1],now)
        elapsed += time.monotonic()-t0
        learned.append(pred[0])
        initial.append(context.values.mean(0))
        ids = [j for j,v in enumerate(rows_seen) if v["operation"]==r["operation"]]
        simple.append(z[ids].mean(0) if ids else z.mean(0))
        match = [j for j in ids if rows_seen[j]["source"]]
        if match and r["source"]:
            keys = q[match,-outlook.VISION_WIDTH-2:-2]
            j = int((keys@x[i,-outlook.VISION_WIDTH-2:-2]).argmax())
            similar.append(z[match[j]])
        else:
            similar.append(simple[-1])
        latest.append(z[-1])
        recent.append(z[-16:].mean(0))
        wide.append(segment.preceding.get(r["source"]))
        changing.append(r["view"] not in train_seen and r["view"] not in seen)
        seen.add(r["view"])
        context = context.appended(r["uid"],x[i],r["arrived"],y[i])
        rows_seen.append(r)
        q,z = torch.cat([q,x[i:i+1]]),torch.cat([z,y[i:i+1]])
    baseline = dict(untrained=torch.stack(initial),mean=train.targets.mean(0).expand_as(y),
                    operation=torch.stack(simple),similar=torch.stack(similar),last=torch.stack(latest),
                    recent16=torch.stack(recent),learned=torch.stack(learned))
    sigma = head.variance.item()
    loss = {k:(p-y).square().sum(1)/sigma for k,p in baseline.items()}
    def stats(ids):
        if not ids:
            return dict(n=0)
        ix = [j for j in ids if wide[j] is not None]
        comparison = {}
        if ix:
            p = torch.stack([wide[j] for j in ix])
            comparison = dict(panorama_n=len(ix),panorama=float((p-y[ix]).square().sum(1).mean()/sigma),
                              paired=float(loss["learned"][ix].mean()))
        return dict(n=len(ids),**{k:round(float(p[ids].mean()),7) for k,p in loss.items()},
                    **comparison)
    records = segment.evidence
    active = sorted({v["activity"] for v in records})
    out = dict(overall=stats(list(range(len(y)))),first=records[0]["before"],last=records[-1]["end"],
               distinct=len(seen),learned_ms=round(1000*elapsed/len(y),5),
               new=stats([i for i,b in enumerate(changing) if b]),
               repeated=stats([i for i,b in enumerate(changing) if not b]),
               groups={op:stats([i for i,r in enumerate(records) if r["operation"]==op])
                       for op in sorted({r["operation"] for r in records})},
               activities={a:stats([i for i,r in enumerate(records) if r["activity"]==a])
                           for a in active})
    return out


def support(data,sequence=None):
    if sequence is None:
        return memory(data)
    context = sequence.context
    for r,k,v in zip(data.evidence,data.inputs,data.targets,strict=True):
        if r["end"]<=data.ancestry["base_through"]:
            continue
        if r["source"]:
            context = context.appended(r["source"],outlook.null_intervention(k,data.latent_size),
                                       r["when"],data.preceding[r["source"]])
        context = context.appended(r["uid"],k,r["arrived"],v)
    return context


def freeze(path,head,train,assessment,sequence=None):
    """Seal the parameters before consulting the final chronological block."""
    from safetensors.torch import save
    if path.parent.stat().st_mode&0o077 or path.parent.is_symlink():
        raise PermissionError("private model directory required")
    rows = train.evidence
    info = dict(format=outlook.FORMAT,implementation=outlook.source(),ancestry=train.ancestry,
                width=head.width,training=digest(rows),through=rows[-1]["end"],
                count=len(rows),passive=len(sequence.query) if sequence else 0,
                sources=digest(sequence.ancestry) if sequence else None,
                development=assessment)
    params = dict(head.state_dict(),metadata=torch.tensor(list(canonical(info).encode()),dtype=torch.uint8))
    with path.open("xb") as f:
        f.write(save(params))
    return resident_cursor.checked(path)


def restore(path,seal):
    from safetensors.torch import load_file
    resident_cursor.checked(path,seal)
    data = load_file(str(path))
    meta = json.loads(data.pop("metadata").numpy().tobytes())
    if (meta["format"]!=outlook.FORMAT or meta["implementation"]!=outlook.source()
            or not all(t.isfinite().all() for t in data.values())):
        raise ValueError("unverified reader")
    head = outlook.Outlook(meta["width"])
    head.load_state_dict(data,strict=True)
    return head.eval().requires_grad_(False),meta


def package(path,fit_path,seal,train,data,sequence=None):
    """Prime inference with outcomes witnessed since fitting, not as new labels."""
    from safetensors.torch import save
    head,metadata = restore(fit_path,seal)
    if (data.ancestry!=metadata["ancestry"] or digest(train.evidence)!=metadata["training"]
            or metadata["sources"]!=(digest(sequence.ancestry) if sequence else None)):
        raise ValueError("training provenance changed")
    context = support(data,sequence)
    refs = {s["uid"]:s["payload"] for s in sequence.ancestry} if sequence else {}
    for row in data.evidence:
        refs[row["uid"]] = row["receipt"]
        if row["source"]:
            refs[row["source"]] = row["observation"]
    if set(refs)!=set(context.ids):
        raise ValueError("missing origins in semantic memory")
    state = dict(metadata,weights=seal,fit=fit_path.name,support=context.ids,
                 payloads=refs,operations=sorted({r["operation"] for r in train.evidence}),
                 last=data.evidence[-1]["end"])
    if path.parent.is_symlink() or path.parent.stat().st_mode&0o077:
        raise PermissionError("private publication required")
    with path.open("xb") as f:
        f.write(save(dict(inputs=context.queries,arrived=context.arrived,observed=context.values,
                          metadata=torch.tensor(list(canonical(state).encode()),dtype=torch.uint8))))
    return dict(name=path.name,seal=resident_cursor.checked(path))
