"""Chronological consolidation of the live state. No executor or authority."""
import argparse
from collections import Counter,deque
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import os
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save

from . import activities as a,consolidate,daily_adapter,episode_code,experience_rows as rows
from . import experience_state as es,frozen_tail
from .actual_trace import Trace
from .conjecture import canonical,digest
from .grounded_link import TemporalLayout


def implementation(episodic=False):
    base = consolidate.implementation(True,True)
    if episodic:
        from . import experience_context
        base[experience_context.__name__] = sha256(Path(experience_context.__file__).read_bytes()).hexdigest()
    return {**base,**{m.__name__:sha256(Path(m.__file__).read_bytes()).hexdigest()
                      for m in (rows,es,daily_adapter)}}


def freeze(path,model,meta):
    if path.parent.stat().st_mode&0o077:
        raise PermissionError("private directory required")
    episodic = getattr(model,"episodic_version",None)
    info = dict(meta,layout=asdict(model.c),sources=implementation(episodic),format=es.FORMAT,episodic=episodic)
    data = dict(model.state_dict(),meta=torch.tensor(list(canonical(info).encode()),dtype=torch.uint8))
    binary = save(data)
    with path.open("xb") as f:
        f.write(binary)
    return sha256(binary).hexdigest()


def compatible_sources(recorded,episodic):
    """Admit the audited answer-span migration without relabelling weights.

    The training path, projections, encoding and tensor shapes are identical.
    Only inference pooling after a late thought boundary changed. Require an
    exact source match for both versions and all other components.
    """
    current = implementation(episodic)
    if recorded==current:
        return True
    previous = "f8306475006c763f9b7c31f867c5a4da4161bad561c893029698dac0b0bf3bd1"
    scoped = "60e8c05654bfe7c8b31aae298cb621580029ce2e8d179d87a9db6d6c14f95731"
    name = daily_adapter.__name__
    return current[name]==scoped and recorded=={**current,name:previous}


def restore(path,identity=None):
    if path.is_symlink() or path.stat().st_mode&0o077:
        raise ValueError("not an owner-only release")
    seal = sha256(path.read_bytes()).hexdigest()
    if identity is not None and seal!=identity:
        raise ValueError("different release")
    data = load_file(str(path))
    meta = json.loads(data.pop("meta").numpy().tobytes())
    if (meta["format"]!=es.FORMAT or not compatible_sources(meta["sources"],meta.get("episodic"))
            or any(not torch.isfinite(v).all() for v in data.values())):
        raise ValueError("incompatible state or encoding")
    factory = es.Resident
    if meta.get("episodic"):
        from .experience_context import Associative,REVISION
        if meta["episodic"]!=REVISION:
            raise ValueError("wrong outcome memory")
        factory = Associative
    model = factory(TemporalLayout(**meta["layout"]))
    model.load_state_dict(data)
    return model.eval().requires_grad_(False),meta,seal


def detach(state):
    return type(state)(*(t.detach().clone() for t in state.last()))


def combine(params,answer):
    # Fixed prior to scoring. Probability of an exact raster difference, not
    # the magnitude of change or the probability of discovering a new fact.
    return .75*params[:,0].sigmoid()+.25*answer.softmax(-1)[:,1]


class Targets:
    def __init__(self,events):
        self.events = events
        self.pairs = list(rows.compare(events))
        self.control = torch.tensor([event.alternative() if event.role==a.ACTOR else es.action()
                                     for event in events])
        # An action uses the prefix before it was committed and never
        # contains its own return. Group all outcomes for one source row.
        self.previous = torch.tensor([max(i-1,0) if e.role==a.ACTOR else i for i,e in enumerate(events)])
        self.label = torch.zeros(len(events),3)
        self.until = torch.zeros(len(events),3,dtype=torch.long)
        for kind,i,j,y in self.pairs:
            n = dict(passive=0,follow=0,time=1,device=2)[kind]
            self.label[i,n] = y
            self.until[i,n] = j

    def take(self,lo,hi,stop):
        valid = (self.until[lo:hi]>0)&(self.until[lo:hi]<stop)
        mask = valid.any(1)&(self.previous[lo:hi]>=lo)
        current = torch.arange(lo,hi)[mask]
        physical = (self.previous[current]==current)
        return (self.previous[current]-lo,self.control[current],physical,
                self.label[current],valid[mask])


def evolve(model,x,*,start=None,step=128):
    prior = start
    parts = []
    for i in range(0,len(x.known),step):
        value = model.advance(x.take(slice(i,i+step)),prior)
        parts.append(value)
        prior = value.last()
    return type(parts[0])(*(torch.cat(field,0) for field in zip(*parts)))


def microbatch(model,tail,x,samples,start=None):
    """Bounded sequence BPTT. The only frozen computation is the prefix."""
    seq = model.advance(x,start)
    r,args,phys,label,mask = samples
    if not len(r):
        return None,detach(seq),{}
    device = seq.latent.device
    r,args,phys,label,mask = [v.to(device) for v in samples]
    state = seq.take(r)
    prediction = model.predict(state,args)
    record = {}
    loss = prediction.sum()*0.
    for n,key in enumerate(("difference","duration","accepted")):
        keep = mask[:,n]
        if not bool(keep.any()):
            continue
        estimate,target = prediction[keep,n],label[keep,n]
        if n==1:
            cost = F.smooth_l1_loss(estimate,target.log1p())
        else:
            cost = F.binary_cross_entropy_with_logits(estimate,target)
        record[key] = cost.detach()
        loss = loss+cost*(1. if n==0 else .08)
    passive = phys&mask[:,0]
    if bool(passive.any()):
        logits,h = model.answer(tail,state.take(passive))
        target = label[passive,0]
        semantic = F.cross_entropy(logits,target.long())
        joint = (combine(prediction[passive],logits)-target).square().mean()
        # Regularise the change to the frozen decoder as well as its output.
        movement = ((h.float()-model.probe.float())/model.probe.float().std()).square().mean()
        loss = loss+.25*semantic+joint+movement
        record.update(semantic=semantic.detach(),movement=movement.detach(),brier=joint.detach())
    return loss,detach(seq),record


def compare_delayed(model,tail,x,samples):
    """Trace a real delayed semantic loss, not a gradient from adjacent metadata."""
    r,_,p,y,m = samples
    for i in range(len(r)-1,-1,-1):
        if not (p[i] and m[i,0]):
            continue
        j = int(r[i])
        steps = x.known[:j-1].nonzero().flatten()
        if not len(steps):
            continue
        source = int(steps[-1])
        content = x.content.float().detach().requires_grad_()
        coded = x._replace(content=content)
        state = model.advance(coded).take([j])
        score,active = model.answer(tail,state)
        loss = F.cross_entropy(score,y[i:i+1,0].long())
        params = [model.write.weight,model.update.weight_hh_l0,model.adapt]
        grad = torch.autograd.grad(loss,[content,*params])
        with torch.no_grad():
            allowed = torch.ones_like(x.known)
            allowed[source] = False
            old = model.advance(x,write_mask=allowed).take([j])
            other,_ = model.answer(tail,old)
        return dict(write=source,read=j,span=j-source,earlier=float(grad[0][source].norm()),
                    layers=[float(v.norm()) for v in grad[1:]],before=other.tolist()[0],
                    after=score.detach().tolist()[0],future=float(grad[0][j+1:].norm()),
                    change=float((active.detach().float()-model.probe.float()).square().mean().sqrt()))
    return None


def optimise(model,tail,x,targets,end,epochs,length,rate,*,start=0,pilot=False):
    begin = time.monotonic()
    model.train().requires_grad_(True)
    params = list(model.parameters())
    if hasattr(model,"metric"):
        metric = [model.metric.weight,model.precision,model.blend,model.recency]
        params = [dict(params=[p for p in params if all(p is not q for q in metric)]),
                  dict(params=metric,lr=rate*12)]
    opt = torch.optim.AdamW(params,lr=rate,weight_decay=.001)
    watched = [model.write.weight,model.update.weight_hh_l0,model.adapt,model.effects[-1].weight]
    before = [p.clone().detach() for p in watched]
    if not all(any(w is p for p in opt.param_groups[0]["params"]) for w in watched):
        raise ValueError("incomplete optimiser")
    delayed = None
    for n in range(epochs):
        state = None
        if start:
            with torch.no_grad():
                state = detach(evolve(model,x.take(slice(0,start))))
        stats = Counter()
        counts = Counter()
        # No batching across the held boundary. All older contributions
        # past the window are detached, with their value preserved.
        for lo in range(start,end,length):
            hi = min(lo+length,end)
            portion = x.take(slice(lo,hi))
            samples = targets.take(lo,hi,end)
            if not delayed:
                delayed = compare_delayed(model,tail,portion,samples)
                if delayed:
                    delayed.update(write=targets.events[lo+delayed["write"]].seq,
                                   read=targets.events[lo+delayed["read"]].seq)
                    print(canonical(dict(delayed=delayed)),flush=True)
            opt.zero_grad(set_to_none=True)
            loss,state,report = microbatch(model,tail,portion,samples,state)
            if loss is None:
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            for k,v in report.items():
                stats[k] += float(v)
                counts[k] += 1
        if n==0 or n+1==epochs or not pilot:
            print(canonical(dict(epoch=n+1,elapsed=round(time.monotonic()-begin,3),
                           changes=[round(float((old-p.detach()).norm()),8) for old,p in zip(before,watched)],
                           training={k:round(v/counts[k],7) for k,v in stats.items()})),flush=True)
    model.eval()
    return delayed


class BaseRates:
    """Causal alternatives. Update after arrival, never from the forecast target."""
    def __init__(self):
        self.recent = deque(maxlen=128)
        self.phase = [Counter() for _ in range(12)]

    def ask(self,sight):
        phase = self.phase[int(sight.time%60//5)]
        rolling = sum(self.recent)/len(self.recent) if self.recent else .5
        return [0.,rolling,phase[1]/sum(phase.values()) if phase else rolling]

    def receive(self,sight,y):
        self.recent.append(y)
        self.phase[int(sight.time%60//5)][int(y)] += 1


@torch.no_grad()
def evaluate(model,tail,x,events,*,after,through,hold_activities=False):
    """Reconstruct a fresh prefix; report corroborated outcomes and opportunity counts."""
    start = time.monotonic()
    targets = Targets(events)
    if hasattr(model,"contextualise"):
        x = model.contextualise(events,x)
    state = evolve(model,x)
    elapsed = time.monotonic()-start
    trends = BaseRates()
    surfaces = set()
    active = {e.activity for e in events if e.seq<=after and e.activity}
    rows_out = []
    trials = []
    for k,i,j,y in targets.pairs:
        e = events[i]
        keep = e.seq>after and events[j].seq<=through
        if k=="passive":
            old = e.frame.screen in surfaces
            surfaces.add(e.frame.screen)
            if keep:
                rows_out.append((i,y,old,not e.activity or e.activity in active,trends.ask(e.frame)))
            trends.receive(e.frame,y)
        elif keep:
            trials.append((k,i,j,y))
    result = dict(pairs=len(rows_out),earlier_activities=len(active),
                  activities=Counter(events[i].activity or "-" for i,*_ in rows_out),
                  actions=Counter(e.command for e in events if e.role==a.ACTOR and after<e.seq<=through))
    if trials:
        index = torch.tensor([i for _,i,_,_ in trials])
        p = model.predict(state.take(targets.previous[index]),targets.control[index])
        for kind,slot in (("device",2),("time",1),("follow",0)):
            hits = [n for n,t in enumerate(trials) if t[0]==kind]
            if not hits:
                continue
            y = torch.tensor([trials[n][3] for n in hits])
            q = p[hits,slot]
            if kind=="time":
                result[kind] = dict(n=len(y),mae=round(float((q.expm1()-y).abs().mean()),5))
            else:
                result[kind] = dict(n=len(y),rate=float(y.mean()),prob=float(q.sigmoid().mean()),
                                    brier=float((q.sigmoid()-y).square().mean()))
    if not rows_out:
        return result
    idx,y,old,same,base = [torch.tensor(z) for z in zip(*rows_out)]
    pred,spoken = [],[]
    for chunk in idx.split(96):
        sub = state.take(chunk)
        pred.append(model.predict(sub,targets.control[chunk]))
        spoken.append(model.answer(tail,sub)[0])
    params,answers = torch.cat(pred),torch.cat(spoken)
    p = combine(params,answers)
    result.update(seconds=round(time.monotonic()-start,4),state_seconds=round(elapsed,4),
                  range=[events[idx[0]].seq,events[idx[-1]].seq],
                  distinct=len({events[i].frame.screen for i in idx}))
    def stats(m):
        n = int(m.sum())
        if not n:
            return dict(n=0)
        # Report every method on the same rows, not only the easiest ones.
        prob = torch.cat((base,p[:,None],params[:,0:1].sigmoid(),answers.softmax(-1)[:,1:]),1)
        score = (prob[m]-y[m,None]).square().mean(0).tolist()
        names = ("unchanged","recent","phase","joint","dynamics","language")
        return dict(n=n,rate=round(float(y[m].mean()),5),mean=round(float(p[m].mean()),5),
                    **{k:round(v,7) for k,v in zip(names,score)})
    mask = ~same if hold_activities else torch.ones_like(same)
    result["primary"] = stats(mask)
    result["changed"] = stats(mask&y.bool())
    result["still"] = stats(mask&~y.bool())
    result["novel"] = stats(mask&~old)
    result["repeat"] = stats(mask&old)
    result["continuing"] = stats(same)
    result["separate"] = stats(~same)
    result["blocks"] = []
    for idxs in torch.tensor_split(torch.arange(len(y)),4):
        selected = torch.zeros_like(mask)
        selected[idxs] = True
        score = stats(selected&mask)
        result["blocks"].append([score.get(k) for k in ("n","joint","recent","phase")])
    return result


def query(language,threads,path):
    """A frozen prefix for the physical forecast, never sent as a behaviour prompt."""
    from . import backbone
    question = "按先前至此刻的实际观察，不再作外部操作，约十秒后再次采样时，160×100 全景会有像素改变吗？答是或否。"
    processor,model,spec = backbone.load(language,threads=threads)
    ids = backbone.choice_ids(processor.tokenizer,("否","是"))
    feed = backbone.prompt(processor,question)
    llm = model.model.language_model
    captured = []
    with torch.no_grad():
        hook = llm.layers[-1].post_attention_layernorm.register_forward_pre_hook(
            lambda _,args:captured.append(args[0][:,-1].clone()))
        try:
            out = llm(input_ids=feed["input_ids"],attention_mask=feed["attention_mask"],
                      use_cache=False).last_hidden_state[:,-1]
        finally:
            hook.remove()
        cue, = captured
        tail = frozen_tail.Tail.from_model(model)
        torch.testing.assert_close(out,tail.hidden(cue,cue),rtol=.01,atol=.02)
    info = dict(revision=spec["revision"],query=question,ids=ids,tokens=feed["input_ids"].numel())
    with path.open("xb") as f:
        f.write(save(dict(cue=cue,meta=torch.tensor(list(canonical(info).encode()),dtype=torch.uint8))))


def fit(trace,bank,prior_path,query_path,language,dst,base_path,end=52500,*,
        epochs=6,length=64,rate=.00055,episodic=True):
    """Train just the selected prefix. Reconstruct all state for every epoch."""
    torch.manual_seed(7)
    prior,earlier = consolidate.restore(prior_path)
    if (earlier["through"]>end or earlier["language"]!=trace.header["revision"]
            or earlier["world"]!=trace.header["world"]):
        raise ValueError("initial weights are not from the available prefix")
    from .source_link import ReferencedView
    # The initial checkpoint predates overlapping effects. Bind its
    # original synchronous prefix, never the incoming evaluation rows.
    n = earlier["examples"]
    from .episode_code import Bank
    first = Bank(dict(bank.meta,events=bank.meta["events"][:n],payloads=bank.meta["payloads"][:n],
                      passages=bank.meta["passages"][:n]),{k:v[:n] for k,v in bank.values.items()})
    if ReferencedView(trace,first).prefix(n)!=earlier["prefix"]:
        raise ValueError("incompatible initial training trace")
    q = load_file(str(query_path))
    info = json.loads(q["meta"].numpy().tobytes())
    if info["revision"]!=trace.header["revision"]:
        raise ValueError("stale language encoding")
    events,x = rows.examples(trace,bank,limit=end)
    factory = es.Resident
    if episodic:
        from .experience_context import Associative
        factory = Associative
    model = factory(prior.c)
    model.initialise(prior,x,q["cue"],info["ids"])
    if episodic:
        x = model.contextualise(events,x)
    tail = frozen_tail.Tail.load(language,info["revision"])
    targets = Targets(events)
    teach = Counter(k for k,*_ in targets.pairs)
    tech = dict(world=trace.header["world"],language=trace.header["revision"],through=end,
        parent=sha256(prior_path.read_bytes()).hexdigest(),objective=info,
        evidence=[e.uid for e in events if e.role in (a.ACTOR,a.INNER,a.REPORT)],
        support=Counter(e.command for e in events if e.role==a.REPORT and e.status in ("confirmed","failed")),
        trace=digest([(e["uid"],e["payload"]) for e in trace.events if e["seq"]<=end]),
        episodes=len(events),targets=teach,layer="last-post-attention",lr=rate,epochs=epochs,window=length)
    identity = freeze(base_path,model,dict(tech,epochs=0))
    print(canonical(dict(initial=identity,training=teach,through=events[-1].seq)),flush=True)
    optimise(model,tail,x,targets,len(events),epochs,length,rate)
    release = freeze(dst,model,tech)
    check,_,_ = restore(dst,release)
    for p,q in zip(model.parameters(),check.parameters(),strict=True):
        torch.testing.assert_close(p,q,rtol=0,atol=0)
    return dict(release=release,verified=True)


def main():
    import sys
    os.umask(0o077)
    if sys.argv[1:2]==["middle"]:
        from .middle_fit import main as consolidate_middle
        return consolidate_middle(sys.argv[2:])
    p = argparse.ArgumentParser()
    p.add_argument("language",type=Path)
    p.add_argument("--threads",type=int,default=1)
    commands = p.add_subparsers(dest="mode",required=True)
    commands.add_parser("query").add_argument("path",type=Path)
    training = commands.add_parser("fit")
    assess = commands.add_parser("evaluate")
    for s in (training,assess):
        s.add_argument("trajectory",type=Path)
        s.add_argument("activations",type=Path)
        s.add_argument("weights",type=Path)
    training.add_argument("prior",type=Path)
    training.add_argument("frozen",type=Path)
    training.add_argument("base",type=Path)
    training.add_argument("--end",required=True,type=int)
    training.add_argument("--without-context",action="store_true")
    assess.add_argument("--after",required=True,type=int)
    assess.add_argument("--through",required=True,type=int)
    assess.add_argument("--separate-activities",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.mode=="query":
        return query(args.language,args.threads,args.path)
    trace = Trace.read(args.trajectory)
    bank = episode_code.Bank.read(args.activations)
    if args.mode=="fit":
        out = fit(trace,bank,args.prior,args.frozen,args.language,args.weights,args.base,
                  args.end,episodic=not args.without_context)
    else:
        model,meta,version = restore(args.weights)
        from .resident_cursor import prefix
        prefix(trace,meta)
        if not meta["through"]<=args.after<args.through<=trace.header["through"]:
            raise ValueError("invalid scoring interval")
        events,x = rows.examples(trace,bank,limit=args.through)
        tail = frozen_tail.Tail.load(args.language,trace.header["revision"])
        out = dict(version=version,score=evaluate(model,tail,x,events,after=args.after,
                   through=args.through,hold_activities=args.separate_activities))
    print(canonical(out))


if __name__=="__main__":
    main()
