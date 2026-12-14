"""Learn to take an extra look using held-out gains, not a handcrafted UI rule."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import torch

from . import second,second_data,sight,sight_data
from .backbone import file_id,resources
from .file_cell import Choice,select,objective


@dataclass
class Course:
    a: torch.Tensor
    b: torch.Tensor
    p: torch.Tensor
    elapsed: torch.Tensor
    later: torch.Tensor
    labels: Choice
    group: torch.Tensor


def merge(records):
    def stack(field):
        return torch.cat([field(x) for x in records])
    return Course(*(stack(lambda x:getattr(x.desk,k)) for k in ("first","second","preference")),
                  stack(lambda x:x.elapsed),stack(lambda x:x.later),
                  Choice(*(stack(lambda x:x.desk.truth[k]) for k in range(3))),
                  stack(lambda x:torch.tensor([v[0] for v in x.desk.clusters])))


def learn(prior,course,replay,rows,seed,steps):
    torch.manual_seed(seed)
    viewer,_ = sight.read(prior)
    net = second.Observer(viewer,len(course.p)//2)
    index = rows.nonzero().flatten()
    net.fresh.center(course.later[index])
    opt = torch.optim.AdamW(filter(lambda v:v.requires_grad,net.parameters()),lr=.0012)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    a,b,p = replay.signals()
    stats = []
    for step in range(steps):
        selected = index[torch.randint(len(index),(32,))]
        sample = torch.randint(len(p),(8,))
        old = net.initial(course.a[selected])
        first = net.core.sense(course.b[selected],old)
        second_view = net.freshen(old,course.later[selected])
        pref = course.p[selected]
        truth = select(course.labels,selected)
        losses = torch.stack([objective(net.decide(first,pref),truth),
                              objective(net.decide(second_view,pref),truth),
                              objective(net.core(a[sample],b[sample],p[sample]),select(replay.truth,sample))])
        loss = losses[0]+losses[1]+.25*losses[2]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        plan.step()
        if step==0 or (step+1)%100==0 or step+1==steps:
            stats.append([step+1,losses.detach().tolist()])
    return net.eval(),stats


@torch.no_grad()
def gather(net,course,mask):
    old = net.initial(course.a[mask])
    glance = net.early(old,course.b[mask],course.elapsed[mask])
    pref = course.p[mask]
    actual = select(course.labels,mask)
    earlier = second_data.successes(net.decide(glance.current,pref),actual)
    later = second_data.successes(net.decide(net.freshen(old,course.later[mask]),pref),actual)
    return glance.features[::2],later.float()-earlier.float()


def prepare(args,seed,fit,dev,original,prior_dev):
    base = args.prior/f"all-{seed}.safetensors"
    baseline,meta = sight.read(base)
    if meta["recipe"]["training"]!=original.info or meta["recipe"]["seed"]!=seed:
        raise ValueError("incorrect base course")
    course = merge(fit)
    glimpses,delta,folds = [],[],[]
    for k in range(3):
        excluded = course.group%3==k
        if (int(excluded.sum())*3!=len(excluded) or not torch.equal(excluded[::2],excluded[1::2])):
            raise ValueError("both preferences and views of each title kept together")
        partial,_ = learn(base,course,original,~excluded,seed+k+91,args.steps)
        x,gain = gather(partial,course,excluded)
        glimpses.append(x)
        delta.append(gain)
        folds.append(dict(omitted=course.group[excluded].unique().tolist(),rows=len(gain),
                          gains=int((gain>0).sum()),losses=int((gain<0).sum())))
        print(seed,k,folds[-1],file=sys.stderr,flush=True)
    net,trace = learn(base,course,original,course.group>=0,seed,args.steps)
    net.risk.fit(torch.cat(glimpses),torch.cat(delta))
    recipe = dict(base=file_id(base),seed=seed,fit=[r.desk.info for r in fit],
                  folds=folds,steps=args.steps,source=file_id(__file__),data=file_id(second_data.__file__))
    where = args.output/f"look-{seed}.safetensors"
    digest = second.save(net,where,recipe)
    check,_ = second.read(where)
    for module in ("norm","ask","head"):
        if any(not torch.equal(x,y) for x,y in zip(getattr(check.core,module).parameters(),
                                                   getattr(baseline,module).parameters(),strict=True)):
            raise ValueError("readout changed")
    with torch.no_grad():
        old = [sight_data.score(m(*prior_dev.signals()),prior_dev)["preferences"] for m in (baseline,check.core)]
        return dict(checkpoint=digest,seed=seed,folds=folds,trace=trace,original_dev=old,
                    learned=sum(p.numel() for p in net.parameters() if p.requires_grad),
                    development={r.desk.info["tag"]:second_data.compare(check,r,baseline) for r in dev})


def run(args):
    started = time.perf_counter()
    torch.set_num_threads(1)
    args.output.mkdir(mode=0o700)
    original = sight_data.load(args.replay,"fit")
    prior_dev = sight_data.load(args.before,"dev")
    def records(split,n):
        result = []
        for style in ("icons","details"):
            tag = style+"-"+split
            data = second_data.load(args.folder/("rapid-"+tag),tag)
            if data.desk.info["clusters"]!=n or data.desk.info["count"]!=n*12:
                raise ValueError("incomplete recordings")
            result.append(data)
        return result
    fit,dev = records("fit",6),records("dev",3)
    runs = [prepare(args,seed,fit,dev,original,prior_dev) for seed in (16033,16039)]
    return dict(training=runs,courses=[dict(timing=s.timing,material=s.desk.info) for s in fit+dev],
                price=second.PRICE,steps=args.steps,source=file_id(__file__),data=file_id(second_data.__file__),
                mechanism=second.version(),elapsed=time.perf_counter()-started,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for name in ("prior","replay","before","folder","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--steps",type=int,default=220)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
