"""Local, chronological consolidation of a *candidate*, never the live owner.

Self-generated language supplies only a retrospective reconstruction task.
External measurements and actual receipts supply the predictive task.
An unavailable effect is not a supervised failure. Measure both tasks on a
later prefix, never update while scoring it.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save

from . import episode_code,episode_pairs,frozen_tail,state_link
from .actual_trace import Trace
from .conjecture import canonical,digest
from .state_link import Layout,Link


FORMAT = "local-consolidation/1"


def implementation(conditional=False,referenced=False):
    from . import grounded_link,source_link
    parts = (episode_code,episode_pairs,frozen_tail,state_link)
    if conditional:
        parts += (grounded_link,)
    if referenced:
        parts += (source_link,)
    return {m.__name__:sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in parts}


def make_view(path,features,conditional=False,referenced=False):
    from .grounded_link import TimedView
    from .source_link import ReferencedView
    trace = Trace.read(path)
    bank = episode_code.Bank.read(features)
    factory = ReferencedView if referenced else TimedView if conditional else episode_pairs.TrainingView
    return factory(trace,bank)


def checkpoint(path,link,data,end,options,parent=None,extra=None):
    if path.parent.stat().st_mode&0o077:
        raise PermissionError("private checkpoint directory required")
    conditional = hasattr(link.c,"episode_size")
    referenced = conditional and link.c.recent==1
    meta = dict(format=FORMAT,layout=asdict(link.c),tail=implementation(conditional,referenced),training=options,
                world=data.trace["world"],language=data.trace["revision"],examples=end,
                through=data.boundary(end),prefix=data.prefix(end),parent=parent,extra=extra)
    header = torch.frombuffer(bytearray(canonical(meta).encode()),dtype=torch.uint8)
    buf = save({**link.state_dict(),"header":header})
    with path.open("xb") as f:
        f.write(buf)
    return sha256(buf).hexdigest()


def restore(path,data=None):
    if path.is_symlink() or path.stat().st_mode&0o077:
        raise PermissionError("private candidate required")
    values = load_file(str(path))
    meta = json.loads(values.pop("header").numpy().tobytes())
    conditional = "episode_size" in meta["layout"]
    referenced = conditional and meta["layout"]["recent"]==1
    if meta["format"]!=FORMAT or meta["tail"]!=implementation(conditional,referenced):
        raise ValueError("different interface or input encoder")
    if data is not None and (meta["prefix"]!=data.prefix(meta["examples"]) or
                             meta["through"]!=data.boundary(meta["examples"])):
        raise ValueError("training ancestry differs")
    if conditional:
        from .grounded_link import Conditional,TemporalLayout
        from .source_link import Referenced
        link = (Referenced if referenced else Conditional)(TemporalLayout(**meta["layout"]))
    else:
        link = Link(Layout(**meta["layout"]))
    if data is not None and data.layout!=link.c:
        raise ValueError("wrong feature geometry")
    if any(not v.isfinite().all() for v in values.values()):
        raise ValueError("non-finite candidate")
    link.load_state_dict(values)
    return link.eval(),meta


def token_batch(data,rows,stride=None):
    """Only the next literal token of each recorded field is supervised."""
    label = data.labels[rows]
    if stride is None:
        i,k = (label>=0).nonzero(as_tuple=True)
    else:
        size = (label>=0).sum(-1)
        i = (size>0).nonzero().flatten()
        k = (rows[i]+stride)%size[i]
    return rows[i],k,label[i,k]


def log_scores(tail,link,data,context,rows,positions,targets,*,read=True,shortlist=None):
    original = data.cue[rows,positions][:,None]
    if read:
        adapted = link.read(original,context.bank(rows,link.c.recent))
    else:
        adapted = original
    h = tail.hidden(original,adapted)[:,0]
    logits = tail.logits(h,shortlist)
    expected = targets if shortlist is None else torch.searchsorted(shortlist,targets)
    return F.cross_entropy(logits,expected,reduction="none"),logits.argmax(-1)==expected


def binary(truth,logits,w):
    if not w.sum():
        return None
    def mean(x):
        return round(float(w@x/w.sum()),6)
    p = logits.sigmoid()
    return dict(rate=mean(truth),mean=mean(p),brier=mean((p-truth)**2),
                nll=mean(F.binary_cross_entropy_with_logits(logits,truth,reduction="none")))


@torch.no_grad()
def score_state(data,ctx,lo,end):
    rows,w = data.eligible(lo,end)
    y = data.targets[rows]
    p = ctx.forecast[rows]
    t = (p[:,1].clamp(0,6).expm1()-y[:,1]).abs()
    return dict(change=binary(y[:,0],p[:,0],w[rows,0]),
                time_mae=round(float(t@w[rows,1]/w[rows,1].sum().clamp_min(1)),5),
                confirmed=binary(y[:,2],p[:,2],w[rows,2]))


def before_commit(model,context):
    """The actual pre-commit memory at each decision, same sensory basis.

    Removing *all* prior writes also removes familiar formats and is not
    enough to demonstrate retrieval of a particular episode.
    """
    def prior(values):
        return torch.cat((torch.zeros_like(values[:1]),values[:-1]),0)
    history = prior(context.recurrent)
    visual = context.sensory
    outcome = model.effects(torch.cat((history,visual.mean(1)),-1))
    return state_link.Context(visual,prior(context.memory),history,outcome)


@torch.no_grad()
def evaluate(tail,model,data,lo,end,batch=48,modes=("base","coupled","without_writes")):
    if lo>=end:
        raise ValueError("missing later experience")
    model.eval()
    rows,_ = data.eligible(lo,end)
    novel,_ = data.eligible(lo,end,novel=True)
    i,k,y = token_batch(data,rows)
    fresh = torch.isin(i,novel)
    result = dict(sample=data.describe(lo,end))
    for mode in modes:
        if mode=="base":
            context = None
        elif mode=="coupled":
            context = data.current(model,end=end)
        elif mode=="before_commit":
            context = before_commit(model,data.current(model,end=end))
        elif mode=="without_writes":
            context = data.current(model,end=end,keep=torch.zeros(end,dtype=torch.bool))
        elif mode=="without_sensory":
            context = model.integrate(torch.zeros_like(model.observe(
                **{k:v[:end] for k,v in data.world.items()})),data.content[:end])
        else:
            raise ValueError("unknown comparison")
        samples = []
        for first in range(0,len(i),batch):
            s = slice(first,first+batch)
            samples.append(log_scores(tail,model,data,context,i[s],k[s],y[s],read=mode!="base"))
        loss,match = (torch.cat(v) for v in zip(*samples))
        def summary(x):
            if not x.any():
                return None
            return dict(n=int(x.sum()),nll=round(float(loss[x].mean()),6),hits=int(match[x].sum()))
        result[mode] = dict(tokens=summary(torch.ones_like(fresh)),novel=summary(fresh))
        if context is not None:
            result[mode].update(score_state(data,context,lo,end))
        print(canonical({mode:result[mode]}),flush=True)
    return result


def optimize(link,tail,data,end,epochs,batch,lr,*,seed=1,reduced=False,offset=0,weight=1.):
    """Chronological recurrence within each prefix. Shuffle only loss positions."""
    link.train()
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(link.parameters(),lr=lr,weight_decay=.01)
    labels = data.labels[:end]
    shortlist = torch.unique(labels[labels>=0]) if reduced else None
    all_rows,w = data.eligible(0,end)
    rows = all_rows[all_rows>=offset]
    if not len(rows):
        raise ValueError("empty training interval")
    stats = []
    before = {k:v.detach().clone() for k,v in link.named_parameters()}
    seconds = time.monotonic()
    for epoch in range(epochs):
        losses,matches,total,steps = 0.,0,0,0
        for r in rows[torch.randperm(len(rows),generator=gen)].split(batch):
            opt.zero_grad(set_to_none=True)
            context = data.current(link,end=int(r.max())+1)
            y = data.targets[r]
            costs = episode_pairs.predictive_loss(context.forecast[r],y,w[r])
            objective = costs.sum()*weight
            i,k,target = token_batch(data,r,epoch)
            if len(i):
                loss,correct = log_scores(tail,link,data,context,i,k,target,shortlist=shortlist)
                objective = objective+loss.mean()
                losses += float(loss.detach().sum())
                matches += int(correct.sum())
                total += len(i)
            if not torch.isfinite(objective):
                raise ValueError("nonfinite learning signal")
            objective.backward()
            torch.nn.utils.clip_grad_norm_(link.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            steps += 1
        stat = dict(epoch=epoch+1,total=total,nll=round(losses/max(1,total),5),correct=matches,steps=steps,
                    elapsed=round(time.monotonic()-seconds,2))
        stats.append(stat)
        print(canonical(stat),flush=True)
    changes = {k:round(float((p.detach()-before[k]).norm()),7) for k,p in link.named_parameters()}
    return dict(changes=changes,epochs=stats)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("trace",type=Path)
    ap.add_argument("features",type=Path)
    ap.add_argument("language",type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--checkpoint",type=Path)
    ap.add_argument("--end",type=int)
    ap.add_argument("--until",type=int)
    ap.add_argument("--epochs",type=int,default=6)
    ap.add_argument("--batch",type=int,default=48)
    ap.add_argument("--lr",type=float,default=.0015)
    ap.add_argument("--weight",type=float,default=1.)
    ap.add_argument("--seed",type=int,default=7)
    ap.add_argument("--reduced",action="store_true")
    ap.add_argument("--conditional",action="store_true")
    ap.add_argument("--referenced",action="store_true")
    ap.add_argument("--threads",type=int,default=1)
    ap.add_argument("--modes",default="base,coupled,before_commit,without_sensory")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    data = make_view(args.trace,args.features,args.conditional,args.referenced)
    tail = frozen_tail.Tail.load(args.language,data.trace["revision"])
    until = args.until or len(data)
    prior = None
    offset = 0
    if args.checkpoint:
        link,previous = restore(args.checkpoint,data)
        prior = sha256(args.checkpoint.read_bytes()).hexdigest()
        offset = previous["examples"]
    else:
        from .grounded_link import Conditional
        if args.referenced:
            from .source_link import Referenced
            link = Referenced(data.layout)
            link.fit_basis(data,args.end)
        else:
            link = (Conditional if args.conditional else Link)(data.layout)
    end = args.end or offset
    if not 0<end<=until<=len(data) or end<offset:
        raise ValueError("invalid temporal partition")
    if args.output:
        if args.output.exists():
            raise FileExistsError("checkpoint exists")
        settings = {k:getattr(args,k) for k in ("epochs","batch","lr","seed","weight","reduced")}
        print(canonical(dict(train=data.describe(offset,end),offset=offset,
                              parameters=sum(p.numel() for p in link.parameters()),settings=settings)))
        report = optimize(link,tail,data,end,offset=offset,**settings)
        seal = checkpoint(args.output,link,data,end,settings,prior,report)
        print(canonical(dict(candidate=seal,changes=report["changes"])),flush=True)
        link,_ = restore(args.output,data)
    elif not args.checkpoint or end!=offset:
        raise ValueError("select a candidate to score")
    if end<until:
        result = evaluate(tail,link,data,end,until,batch=args.batch,modes=args.modes.split(","))
        print(canonical(dict(report=result)),flush=True)


if __name__=="__main__":
    main()
