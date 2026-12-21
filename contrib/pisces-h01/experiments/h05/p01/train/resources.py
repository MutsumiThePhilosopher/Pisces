"""Measured per-model local inference latency + analytical MACs, dev synthetic only."""
from __future__ import annotations
import argparse,json,resource,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import Core,load_core,state_resources,EVENT_DIM,QUERY_DIM,NCLASS
from p01_schema import event,query

def analytic(m,n):
    h=m.hidden;r=m.read_hidden;k=m.key_dim;v=m.value_dim
    if m.kind=="gru":ev=3*h*(EVENT_DIM+1+h)
    elif m.kind=="lstm":ev=4*h*(EVENT_DIM+1+h)
    elif m.kind=="static":ev=EVENT_DIM*h
    elif m.kind=="matrix":
        # K residual, shared entity projection, V, two read-gates; read + outer.
        # Excludes nonlinearity, normalization scalar ops, elementwise clamp.
        ev=EVENT_DIM*k+16*k+EVENT_DIM*v+2*(EVENT_DIM+v)+2*k*v
    else:ev=0
    q=0 if m.kind!="matrix" else QUERY_DIM*k+16*k+k*v
    head=(m.feature_dim+QUERY_DIM)*r+r*NCLASS
    return {"event_Macs":ev,"read_Macs":q+head,"complete_Macs":n*ev+q+head}

def sample_events(n):
    rng=np.random.default_rng(50433)
    return [event("SET",int(rng.integers(16)),value=int(rng.integers(4)),elapsed=int(rng.integers(1,6))) for _ in range(n)]

def profile(m,n,reps=128):
    x=sample_events(n)
    q=query("VALUE",entity=0)
    with torch.no_grad():
        for _ in range(10):
            s=m.initialize()
            for row in x:s=m.observe(s,row)
            _=m.readout(s,q)
        enc=[];rd=[];full=[]
        for _ in range(reps):
            start=time.perf_counter()
            s=m.initialize()
            for row in x:s=m.observe(s,row)
            mid=time.perf_counter();_ = m.readout(s,q);end=time.perf_counter()
            enc.append(mid-start);rd.append(end-mid);full.append(end-start)
        return {"event_n":n,"repeats":reps,"mean_s":float(np.mean(full)),"median_s":float(np.median(full)),
                "encode_median_s":float(np.median(enc)),"readout_median_s":float(np.median(rd)),
                **analytic(m,n)}

def main():
    p=argparse.ArgumentParser();p.add_argument("weights");p.add_argument("--out",required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    m=load_core(a.weights)
    result={"weights":a.weights,"kind":m.kind,"resources":state_resources(m),"measure":[profile(m,6),profile(m,38)],
            "fresh_process_maxrss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "analytical_mac_caveat":"Dense multiply/outer approximations, no wall/FLOP equivalence; one CPU thread and no external APIs."}
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=="__main__":main()
