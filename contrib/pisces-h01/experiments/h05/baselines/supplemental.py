"""Post-registration diagnostic, no tuning/retraining on main blind test."""
import json,time
from pathlib import Path
import numpy as np
import torch
from data import *
from core import load_core,encode_history
from run import scores,KIND_SIZES,TICKS
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def irrelevant_features(h,n):
    # Public history ONLY, no query or truth. Choose unused name hash buckets,
    # so no existing entity is affected by these independent visible statements.
    used=np.flatnonzero(np.stack(h.events)[:,9:17].sum(0)+np.stack(h.events)[:,17:25].sum(0))
    spare=list(set(range(8))-set(used))
    rng=np.random.default_rng(int(hashlib.sha256(h.world.encode()).hexdigest()[:12],16))
    out=[]
    for _ in range(n):
        k=int(rng.choice(spare))
        while True:
            name=f"irrelevant-{rng.integers(2**52):013x}"
            if bucket(name)==k: break
        out.append(encode("set",name,value=int(rng.integers(4)),elapsed=int(rng.integers(1,6))))
    return out

import hashlib
def main():
    base=Path("results"); manifest=json.loads((base/"manifest.json").read_text())
    args=manifest["args"]
    # Retain main test world ids; post-hoc evaluation only, no weight updates.
    cases=dataset("test",args["test_n"],args["length"],True)
    x,q,y=arrays(cases)
    xf={n:np.stack([np.stack(c.history.events+irrelevant_features(c.history,n)) for c in cases]) for n in (4,16,32)}
    nontrivial=[]
    # Evaluator-only identify whether a true one-hop answer differs from two-hop.
    for i,c in enumerate(cases):
        if c.history.family!=TRANSFER: continue
        sd=int(c.history.world.rsplit(":",1)[1])
        _,t=history(sd,"test",TRANSFER,args["length"])
        a=next(n for n in t.names if bucket(n)==int(c.query[9:17].argmax()))
        if t.states[t.links[a]]!=c.expected:
            nontrivial.append(i)
    q=torch.as_tensor(q); x=torch.as_tensor(x)
    output={"warning":"fixed elapsed diagnostic uses integer/clamped time feature buckets, so changes in tick count also alter per-tick elapsed cue. This isolates externally-specified elapsed, not exact integration. No retraining. Supplemental analysis of frozen main test, not replacement performance.","cases":len(cases),"twohop_nontrivial_indices":nontrivial,"all":{}}
    with torch.no_grad():
        for kind in KIND_SIZES:
            for seed in (11,23,47):
                model=load_core(base/f"{kind}-s{seed}.npz")
                s=encode_history(model,x)
                controls={}
                for t in TICKS:
                    controls[f"fixedelapsed4_ticks{t}"]=model.readout_tensor(model.advance(s,4,t),q)
                controls["clock_only_4"]=model.readout_tensor(model.advance(model.initialize(batch=len(y)),4,4),q)
                for n,a in xf.items():
                    controls[f"extra_unrelated_{n}"]=model.readout_tensor(encode_history(model,torch.as_tensor(a)),q)
                per={f:{k:scores(v[ix],y[ix]) for k,v in controls.items()} for f in FAMILIES+(TRANSFER,) for ix in [np.array([i for i,c in enumerate(cases) if c.history.family==f])]}
                ix=np.array(nontrivial,dtype=int);per["twohop_nontrivial"]={k:scores(v[ix],y[ix]) for k,v in controls.items()}
                # Additional 0/4 original tick controls on distinguishing subset, no oracle.
                for t in (0,4,8): per["twohop_nontrivial"][f"original_ticks{t}"]=scores(model.readout_tensor(model.advance(s,t,t),q)[ix],y[ix])
                output["all"][f"{kind}-s{seed}"]={"per_family":per}
    (base/"supplemental.json").write_text(json.dumps(output,allow_nan=False))
    (base/"data_and_code_lock.json").write_text(json.dumps({"rules":RULE_SPLITS,
         "source_code_sha256":{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ["schema.py","data.py","core.py","run.py","supplemental.py","PREREG.md"]},
         "train_and_test_manifest_sha256":hashlib.sha256((base/"manifest.json").read_bytes()).hexdigest()},indent=2))
    print("Supplemental",len(cases),"cases,","nontrivial distinct hop target",len(nontrivial))
if __name__=="__main__": main()
