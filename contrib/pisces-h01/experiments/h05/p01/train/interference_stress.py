"""Exploratory dev-only stress after fixed main memory training; no new training.
Query valid late entities too; interleave unrelated suffix without side-channel to model.
Do not use these results to select confirm weights or change G12 thresholds.
"""
from __future__ import annotations
import argparse,json,time,sys,hashlib,resource
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import load_core
from p01_data import sample_history,oracle
from p01_schema import decode_event,query,UNKNOWN

def encode(m,x):
    s=m.initialize()
    for a in x:s=m.observe(s,a)
    return s

def make_interleave(base,extras,rng):
    out=[];a=b=0
    while a<len(base) or b<len(extras):
        # Random merge respecting both operand orders, independent of query.
        choose=(b==len(extras)) or (a<len(base) and rng.random()<((len(base)-a)/(len(base)+len(extras)-a-b)))
        if choose:out.append(base[a]);a+=1
        else:out.append(extras[b]);b+=1
    return np.stack(out)

def run(path,n=128):
    m=load_core(path);rows=[];t0=time.perf_counter()
    with torch.no_grad():
        for i in range(n):
            seed=91_000_000+i
            h,_=sample_history("diagnostic",seed,"F04",4,distractors=32)
            base,_=sample_history("diagnostic",seed,"F04",4,distractors=0)
            assert np.array_equal(h.events[:len(base.events)],base.events)
            mixed=make_interleave(base.events,h.events[len(base.events):],np.random.default_rng(seed+1))
            # Both snapshots computed BEFORE query generation in evaluator.
            s=encode(m,h.events);t=encode(m,mixed)
            old=set(base.entities);new=set()
            for a in h.events[len(base.events):]:
                z=decode_event(a)
                if z["op"] in ("SET","REVISE","OBSERVATION") and z["entity"] not in old:new.add(z["entity"])
            for kind,ids in (("original",sorted(old)),("late_visible",sorted(new))):
                for e in ids:
                    q=query("VALUE",entity=e)
                    gold=oracle(h.events,q,h.nvalues)
                    assert oracle(mixed,q,h.nvalues)==gold
                    if gold==UNKNOWN:continue
                    p=int(np.argmax(m.readout(s,q)));pm=int(np.argmax(m.readout(t,q)))
                    rows.append({"world":h.world,"entity":e,"group":kind,"truth":gold,"suffix_pred":p,"interleaved_pred":pm})
    counts={}
    for group in ("original","late_visible"):
        rr=[z for z in rows if z["group"]==group]
        by={}
        for z in rr:
            by.setdefault(z["world"],[]).append(z)
        for cond in ("suffix","interleaved"):
            val=[np.mean([z[cond+"_pred"]==z["truth"] for z in w]) for w in by.values()]
            counts[group+"_"+cond]={"worlds":len(by),"q":len(rr),"world_weighted_accuracy":float(np.mean(val)),
                                      "question_accuracy":float(np.mean([z[cond+"_pred"]==z["truth"] for z in rr]))}
    return {"model_sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "rows":rows,"metrics":counts,"wall_s":time.perf_counter()-t0,
            "rss_peak_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "note":"diagnostic new seed namespace; no labels/access read by model. F04 original trained suffix target partition and late queried entity stress, not original G2 criterion."}

def main():
    p=argparse.ArgumentParser();p.add_argument("path");p.add_argument("--out",required=True);p.add_argument("--n",type=int,default=128);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=run(a.path,a.n);Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps(r["metrics"],sort_keys=True))
if __name__=="__main__":main()
