"""Independent G3/G4 anti-shortcut stratum (not unconditional primary).

Only known onehop and multihop targets with different answers. Model history is
encoded before evaluator constructs candidate queries. Selection predicate uses
oracle truth, never candidate predictions. First eligible query per world;
same candidate world stream and filter across all seeds/models.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from confirm import TorchAdapter,NumpyAdapter,world_seed,hashfile,bootci,summary
from p01_data import *
def first_eligible(h,qs):
    for j,q in enumerate(qs.features):
        b=decode_query(q)
        if b["op"]!="FOLLOW" or b["hops"]<=1:continue
        one=query("FOLLOW",b["entity"],b["relation"],1,b["actions"])
        y=int(oracle(h.events,q,h.nvalues));yo=int(oracle(h.events,one,h.nvalues))
        if y!=yo and y!=UNKNOWN and yo!=UNKNOWN:
            assert y==int(qs.labels[j]);return j,yo
    return None
def select_state(state,ids):
    return {k:v[ids] for k,v in state.items()} if isinstance(state,dict) else state[ids]
def main():
    ap=argparse.ArgumentParser()
    for a in ("candidate","candidate_sha256","kind","seed","out"):ap.add_argument("--"+a.replace("_","-"),required=True)
    ap.add_argument("--k",type=int,default=4);ap.add_argument("--n",type=int,default=512);ap.add_argument("--cap",type=int,default=8192);ap.add_argument("--diagnostic",action="store_true")
    a=ap.parse_args()
    if a.seed=="-":a.seed=sys.stdin.read().strip()
    if not a.diagnostic:
        assert hashlib.sha256(a.seed.encode()).hexdigest()==(ROOT/"prereg/blind_seed_g35.sha256").read_text().strip()
        assert a.n==512 and a.cap==8192 and hashfile(a.candidate)==a.candidate_sha256
    m=(NumpyAdapter if a.kind=="numpy" else TorchAdapter)(a.candidate,a.kind)
    rows=[];reject=[];seen=[];t0=time.perf_counter()
    for start in range(0,a.cap,32):
        batch=[]
        for i in range(start,min(start+32,a.cap)):
            h,t=sample_history("confirm",world_seed(a.seed,"F05_COMB_distinct",i),"F05_COMB",4)
            batch.append((i,h,t,world_seed(a.seed,"F05_COMB_distinct",i,"query")))
        bylen={}
        for idx,h,t,qs in batch:bylen.setdefault(len(h.events),[]).append((idx,h,t,qs))
        pending={}
        for seq in bylen.values():
            s=m.encode(np.stack([h.events for i,h,t,qs in seq]))
            kept=[]
            for j,(i,h,t,qs_seed) in enumerate(seq):
                qs=sample_queries(h,t,qs_seed,n=8)
                e=first_eligible(h,qs)
                if e is None:pending[i]=None
                else:
                    qidx,one=e;kept.append((j,i,h,qs,qidx,one))
            if kept:
                ss=select_state(s,[k[0] for k in kept]);q=np.stack([x[3].features[x[4]:x[4]+1] for x in kept])
                modes={"base":m.out(ss,q,ticks=a.k,elapsed=0),"zero":m.out(m.zero(ss),q,ticks=a.k,elapsed=0)}
                if a.kind=="deliberation" and getattr(m.m,"kind","")!="shallow":
                    for k in (0,1,2,4,8,16):modes[f"tick{k}"]=m.out(ss,q,ticks=k,elapsed=0)
                    for k in ("freeze","shuffle"):modes[k]=m.out(ss,q,ticks=a.k,intervention=k,elapsed=0)
                for z,(_,i,h,qs,qi,one) in enumerate(kept):
                    pending[i]={"world":h.world,"candidate_index":i,"gold":[int(qs.labels[qi])],"onehop_gold":int(one),"query_index":qi,
                        "strata":[qs.strata[qi]],"logits":{k:np.asarray(y[z],np.float32).tolist() for k,y in modes.items()}}
        for i,h,t,qs in batch:
            seen.append(i);r=pending[i]
            if r is None:reject.append({"candidate_index":i,"world":h.world,"reason":"no known distinct onehop/multihop query"})
            else:rows.append(r)
            if len(rows)>=a.n:break
        if len(rows)>=a.n:break
    metrics={k:summary(rows,k) for k in rows[0]["logits"]} if rows else {}
    if "tick0" in metrics:
        d=[float(np.argmax(w["logits"]["base"],-1)[0]==w["gold"][0])-float(np.argmax(w["logits"]["tick0"],-1)[0]==w["gold"][0]) for w in rows]
        metrics["base"]["gain_vs_tick0"]={"mean":float(np.mean(d)),"ci":bootci(d)}
    report={"candidate_sha256":hashfile(a.candidate),"kind":a.kind,"diagnostic":a.diagnostic,"stage":"g35","conditional_stratum":"F05_COMB known distinct multihop vs onehop","n":len(rows),"target_n":a.n,"candidate_cap":a.cap,"candidate_worlds_considered":len(seen),"rejected_n":len(reject),"rejected":reject,"summary":metrics,"raw":rows,"wall_seconds":time.perf_counter()-t0}
    Path(a.out).write_text(json.dumps(report,allow_nan=False));print("accepted",len(rows),"considered",len(seen),"accuracy",metrics.get("base",{}).get("accuracy"))
if __name__=="__main__":main()
