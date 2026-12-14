"""One command for the local joined workflow, cold restart and paired controls."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import joint_session,joint_trial,joint_world
from .backbone import file_id,resources
from .joint_trial import ARMS,Pipe,history,play,scenario,seal


def summarise(rows):
    live = [r for r in rows if not r["withdraw"]]
    if not live:
        return dict(n=len(rows),permitted=0)
    average = lambda seq:sum(seq)/len(live)
    future = [r for r in live if not r["available"]]
    active = [r for r in live if r["learned"] and r["changed"]]
    receipts = [r["feedback"] for r in live if r["feedback"]["surprise"] is not None]
    totals = {k:sum(r[k] for r in rows) for k in
              ("voluntary","lookup","opened","missed","learned","past_due","withdraw","retired","duplicate")}
    main = {k:sum(r["primary"][k] for r in live) for k in
            ("speech","forecast","effect","joint","certain_error","unknown")}
    group = {}
    for name in joint_world.LABELS:
        focal = [r for r in live if r["role"]==name]
        group[name] = [len(focal),sum(r["primary"]["joint"] for r in focal)]
    def condition(which):
        return dict(n=len(which),joint=sum(r["primary"]["joint"] for r in which),
                    confident_error=sum(r["primary"]["certain_error"] for r in which),
                    abstained=sum(not r["went"] for r in which))
    return dict(n=len(rows),permitted=len(live),events=totals,primary=main,by_query=group,
                related=sum(r["subsequent"]["joint"] for r in live),
                both=sum(r["primary"]["joint"] and r["subsequent"]["joint"] for r in live),
                before_native=sum(r["original"]["joint"] for r in live),
                limited=sum(r["limited"] for r in live),physical=sum(r["went"] for r in live),
                nonempty=sum(r["target"] for r in live),correct_wait=sum(r["abstained_correctly"] for r in live),
                loss=average([r["primary"]["brier"] for r in live]),
                price=sum(r["paid"] for r in rows),net=(main["joint"]-sum(r["paid"] for r in rows))/len(rows),
                each=[sum(r["roles"][i] for r in live) for i in range(5)],
                every=sum(r["all_correct"] for r in live),
                reactions=dict(observed=len(receipts),moved=sum(x["change"]>1.e-5 for x in receipts),
                               mean_bits=sum(x["surprise"] for x in receipts)/max(1,len(receipts))),
                unsupported=condition(future),supported=condition([r for r in live if r["available"]]),
                changed_read=condition(active),routes=dict(Counter(r["route"] for r in rows)),
                seal=seal(rows))


def paired(first,other):
    if len(first)!=len(other) or any(a["withdraw"]!=b["withdraw"] for a,b in zip(first,other,strict=True)):
        raise ValueError("unmatched trials")
    live = [(a,b) for a,b in zip(first,other,strict=True) if not a["withdraw"]]
    if not live:
        return {}
    def compare(values):
        x = np.asarray(values,dtype=float)
        samples = np.random.default_rng(598718)
        sims = np.concatenate([x[samples.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(50)])
        return dict(delta=float(x.mean()),interval=np.quantile(sims,[.025,.975]).tolist(),
                    improved=int((x>0).sum()),worse=int((x<0).sum()))
    delta = lambda a,b:int(a["primary"]["joint"])-int(b["primary"]["joint"])
    difference = compare([delta(a,b) for a,b in live])
    utility = compare([(delta(a,b) if not a["withdraw"] else 0)-a["paid"]+b["paid"]
                       for a,b in zip(first,other,strict=True)])
    both = compare([int(a["all_correct"])-int(b["all_correct"]) for a,b in live])
    return dict(primary=difference,utility=utility,every=both,
                related=compare([int(a["subsequent"]["joint"])-int(b["subsequent"]["joint"])
                                 for a,b in live]),
                lookup=sum(a["route"]!=b["route"] for a,b in live),
                contents=sum(a["learned"]!=b["learned"] for a,b in live),
                page=sum(a["page"]!=b["page"] for a,b in live),
                words=sum(a["word"]!=b["word"] for a,b in live))


def people(first,swap):
    groups = [(a,b) for a,b in zip(first,swap,strict=True) if not a["withdraw"] and a["changed"]]
    def count(rows):
        pair = [all(a["roles"][2:4]) and all(b["roles"][2:4]) for a,b in rows]
        stable = [all(a["utterances"][j]==b["utterances"][j] and a["belief"][j]==b["belief"][j]
                      for j in (0,1,4)) for a,b in rows]
        both = [all(a["roles"]) and all(b["roles"]) for a,b in rows]
        return dict(n=len(rows),correct_on_both_people=sum(pair),unaffected=sum(stable),all=sum(both),
                    switched=sum(all(a["utterances"][j]!=b["utterances"][j] for j in (2,3)) for a,b in rows))
    if any(a["route"]!=b["route"] or a["learned"]!=b["learned"] for a,b in groups):
        raise ValueError("a future person changed earlier inquiry")
    return dict(changed=count(groups),received=count([q for q in groups if q[0]["learned"]]))


def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    if (len(set(args.arms))!=len(args.arms) or "main" not in args.arms or not 1<=args.count<=4096
            or args.split=="test" and args.trace or not 0<=args.price<=1.):
        raise ValueError("bounded paired trial; illustrative examples on development material only")
    if not args.model and set(args.arms)&{"no_read","no_revise"}:
        raise ValueError("two native cuts require the native reader")
    trials = {k:[] for k in args.arms}
    db = joint_world.Calendar()
    try:
        with Pipe(args) as actor:
            for j in range(args.count):
                seed = args.seed+j
                item = scenario(args.split,seed,args.transfer)
                alternative = None
                if "substitute" in trials:
                    window = joint_world.file_history(args.split,seed+18574161,args.transfer)
                    alternative = history(window)
                for key in trials:
                    observation = play(actor,db,item,seed,key,native=actor.native,
                                       alternative=alternative,price=args.price,record=args.trace)
                    trials[key].append(observation)
                if "cold" in trials and trials["main"][-1]!=trials["cold"][-1]:
                    raise ValueError("restore diverged")
                if j<2 or (j+1)%32==0:
                    print(j+1,len(actor.restores),round(time.monotonic()-start,2),
                          file=sys.stderr,flush=True)
            if "cold" in trials and not actor.restores:
                raise ValueError("no unresolved lookup reached the cold boundary")
    finally:
        db.close()
    scores = {name:summarise(rows) for name,rows in trials.items()}
    if any(t.get("events",{}).get("withdraw")!=t.get("events",{}).get("retired") for t in scores.values()):
        raise ValueError("withdrawal mismatch")
    pairs = {k:paired(trials["main"],v) for k,v in trials.items() if k not in ("main","other_person")}
    views = people(trials["main"],trials["other_person"]) if "other_person" in trials else None
    source = {x.__name__:file_id(x.__file__) for x in (joint_world,joint_trial,joint_session)}
    source["driver"] = file_id(__file__)
    native = {k:file_id(getattr(args,k)) for k in ("reader","book")} if args.model else None
    return dict(source=source,owner=actor.ready,workspace=file_id(args.workspace),native=native,
                protocol=dict(count=args.count,seed=args.seed,split=args.split,price=args.price,
                              transfer=args.transfer,arms=args.arms),
                scores=scores,paired=pairs,people=views,recovery=actor.restores,rows=trials,
                resources=resources(),elapsed=time.monotonic()-start)


def parser():
    p = joint_session.parser()
    p.set_defaults(seed=8117342)
    p.add_argument("--count",type=int,default=64)
    p.add_argument("--split",choices=("dev","test"),default="dev")
    p.add_argument("--transfer",action="store_true")
    p.add_argument("--price",type=float,default=.0125)
    p.add_argument("--trace",action="store_true")
    p.add_argument("--arms",nargs="+",choices=list(ARMS),
                   default=["main","cold","quiet","blind","no_text","no_share","old","other_person"])
    return p


if __name__=="__main__":
    print(json.dumps(run(parser().parse_args()),allow_nan=False,separators=(",",":")))
