"""Locked cross-environment test. Paired resampling unit is one activity stream."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import relay_run,transfer
from .backbone import file_id,resources
from .relay_run import ARMS,play,summarize,load


SEEDS = tuple(1384711+i*3911 for i in range(12))
LENGTH = 48


def value(rows):
    success = [r for r in rows if r["checked_release"]]
    if not success:
        raise ValueError("empty group")
    reward = sum(r["direct"]["effect"]+r["downstream"]["effect"] for r in success)
    fee = sum(r["idle_spent"]+r["tool_fee"] for r in rows)
    return [sum(r[v] for r in success) for v in ("both","all")]+[len(success),reward-fee,len(rows)]


def fractions(x):
    return np.stack((x[...,0]/x[...,2],x[...,1]/x[...,2],x[...,3]/x[...,4]),-1)


def contrast(a,b):
    """Difference and 95% interval, preserving trace membership and sizes."""
    x = np.asarray(a,dtype=float)
    y = np.asarray(b,dtype=float)
    if (x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=5 or len(x)<2 or
            np.any(x[:,2]<=0) or np.any(x[:,4]<=0) or not np.array_equal(x[:,[2,4]],y[:,[2,4]])):
        raise ValueError("denominator or pair mismatch")
    ind = np.random.default_rng(61531).integers(0,len(x),size=(10000,len(x)))
    delta = fractions(x.sum(0))-fractions(y.sum(0))
    draws = fractions(x[ind].sum(1))-fractions(y[ind].sum(1))
    lo,hi = np.quantile(draws,[.025,.975],axis=0)
    return {name:dict(delta=float(d),interval=[float(l),float(h)])
            for name,d,l,h in zip(("both","all","net"),delta,lo,hi,strict=True)}


def report(cases,rows):
    whole = summarize(rows)
    def part(subset):
        lives = [r for r in subset if r["checked_release"]]
        return dict(total=len(subset),live=len(lives),both=sum(x["both"] for x in lives),
                    all=sum(r["all"] for r in lives),direct=sum(r["direct"]["joint"] for r in lives),
                    direct_unknown=sum(r["direct"]["unknown"] for r in lives),
                    confident_wrong=sum(r["direct"]["certain_error"] for r in lives),
                    delayed=sum(x["disposition"]=="TIMEOUT" for x in lives),
                    fresh=sum(r["idle"]=="received" for r in subset),
                    checked=sum(r["route"]>0 for r in subset),feedback=sum(r["updated_trust"] for r in lives))
    for name in ("normal","delayed_sync","local_repaired"):
        whole[name] = part([r for r in rows if r["phase"]==name])
    pairs = list(zip(cases,rows,strict=True))
    for name,unknown in (("pending",True),("announced",False)):
        whole[name] = part([r for case,r in pairs if (case.truth()[0]==7)==unknown])
    whole["interruption"] = part([r for r in rows if r["interrupted"]])
    return whole


def run(args):
    torch.set_num_threads(1)
    begin = time.perf_counter()
    model = load(args)
    # The evaluator retains the scenes separately, never passed to Loop.
    # Disable tokenizer subword caching as an additional hygiene measure.
    bpe = model.stream.tokenizer.model
    bpe._clear_cache()
    bpe._resize_cache(0)
    groups = [list(transfer.stream(seed,LENGTH)) for seed in SEEDS]
    flat = [x for situations in groups for x in situations]
    records = {}
    for key in (("main",) if args.primary_only else ARMS):
        start = time.perf_counter()
        combined,stats,signatures = [],[],[]
        for seed,items in zip(SEEDS,groups,strict=True):
            run_info,entries = play(model,items,ARMS[key],seed+4)
            signatures.append(run_info["digest"])
            stats.append(value(entries))
            combined.extend(entries)
        if key=="reboot" and signatures!=records["main"]["digests"]:
            raise ValueError("restored outcomes differ")
        values = report(flat,combined)
        records[key] = dict(digests=signatures,clusters=stats,summary=values,
                            elapsed=time.perf_counter()-start,settings=run_info["settings"])
        print(key,values["completed"],values["both"],values["all"],round(values["score_less_fees"],4),
              round(records[key]["elapsed"],3),file=sys.stderr,flush=True)
    diffs = {key:contrast(records["main"]["clusters"],result["clusters"])
             for key,result in records.items() if key!="main"}
    return dict(protocol=dict(seeds=SEEDS,length=LENGTH,actor=model.contract,
                              small=model.stream.identity["weights"],source=file_id(__file__),scenario=file_id(transfer.__file__),
                              runtime=file_id(relay_run.__file__),simulator=file_id(Path(__file__).with_name("relay_world.py")),
                              conditions="Natural text simulator. No account. 12 sequences of 48 each. Fixed clocks per scene.",
                              note="The calendar is an in-memory SQLite database. Other services and links are simulated."),
                arms=records,main_minus=diffs,resampling=dict(draws=10000,seed=61531,unit="independent stream"),
                resources=resources(),elapsed=time.perf_counter()-begin)


if __name__=="__main__":
    cli = relay_run.parser()
    cli.add_argument("--primary-only",action="store_true")
    args = cli.parse_args()
    if args.length!=96 or args.seed!=518293:
        cli.error("locked split uses a list of fixed seeds")
    print(json.dumps(run(args),indent=2,allow_nan=False))
