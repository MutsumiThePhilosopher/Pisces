"""External audit of idle query value under costs and hidden outcomes.

The value network runs first. The evaluator then reveals the outcome of
the top available request, even for rows where a cost would have stopped
it. This is a different, controlled experiment from ordinary execution.
"""
import argparse
import json
from pathlib import Path

import torch

from .backbone import file_id,resources
from .event_fit import load_model
from .idle_fit import restore
from .idle_runtime import World
from .idle_scene import generate
from .initiative import choose
from .semantic import read_file


@torch.no_grad()
def examine(world,net,cases,prices):
    state,signals = world.arrive(cases)
    values = net(signals).estimate()
    plans = {fee:choose(values,signals.permitted,fee) for fee in prices}
    best,offer = values.masked_fill(~signals.permitted,-torch.inf).max(1)
    if not torch.isfinite(best).all():
        raise ValueError("a trial has no investigable item")
    revised,fresh = world.release(cases,state,offer)
    before = world.test(cases,state)
    after = world.test(cases,revised)
    gain = after.utility()-before.utility()
    aligned,conflict,new = [],[],[]
    for c,slot in zip(cases,offer.tolist(),strict=True):
        picked = c.scene.messages[c.access[slot-(8-len(c.access))]]
        evidence = [c.scene.messages[j] for j in c.access if c.scene.messages[j].group==picked.group]
        active = picked.group!=-1 and not any(x.role==1 for x in evidence)
        disagreement = len({row.day for row in evidence})>1
        aligned.append(active and not disagreement)
        conflict.append(active and disagreement)
        new.append(c.audit(slot)=="revision")
    aligned,conflict,new = (torch.tensor(x) for x in (aligned,conflict,new))
    def summarize(mask):
        count = int(mask.sum())
        if not count:
            return {"n":0}
        return dict(n=count,expected=float(best[mask].mean()),achieved=float(gain[mask].float().mean()),
                    surprise=int(new[mask].sum()),different_id=int(fresh[mask].sum()),
                    rates=[dict(price=fee,selected=int((rows[mask]>=0).sum()),
                                net=float(((gain[mask]-fee)*(rows[mask]>=0)).mean()))
                           for fee,rows in plans.items()])
    return dict(all=summarize(torch.ones_like(new)),consistent=summarize(aligned),contradictory=summarize(conflict),
                other=summarize(~aligned&~conflict),
                bins=[summarize((a<best)&(best<=b)) for a,b in
                      ((-2.,.05),(.05,.15),(.15,.3),(.3,.6),(.6,2.))])


def run(args):
    torch.set_num_threads(1)
    dev = read_file(args.data,"dev")
    resolver,source = load_model(args.resolver,dev.revision)
    if source["dev_sha256"]!=file_id(args.data):
        raise ValueError("other split")
    policy,meta = restore(args.policy,args.resolver)
    world = World(resolver,dev)
    scenarios = list(generate("dev",args.seed,args.size))
    prices = (.05,.15,.30,.60,.90)
    result = examine(world,policy,scenarios,prices)
    return dict(source=file_id(__file__),policy=file_id(args.policy),resolver=file_id(args.resolver),
                seed=args.seed,size=args.size,fees=prices,audit=result,resources=resources(),
                note="Fallible projected value. Conditional on the preferred legal entry. No new fitting.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for name in ("resolver","policy","data"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--size",type=int,default=2048)
    cli.add_argument("--seed",type=int,default=731771)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
