"""Independent G35 scorer on heldout commitment (not trainer evaluation).
Uses same visible dataset protocol, separate history/query RNG, paired world
bootstrap, primary query K8 elapsed0 and idle K4 elapsed16.
"""
import argparse,json,hashlib,sys,time,collections,resource
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from confirm import TorchAdapter,CONDITIONS,world_seed,hashfile,summary,bootci,rotate_visible
from p01_data import *
class G35Adapter(TorchAdapter):
    def __init__(self,p,family):
        super().__init__(p,"deliberation");self.family=family
    def out(self,s,q,ticks=0,intervention="none",idle=0,elapsed=0):
        # exact query public elapsed 0 for G4, unless fixed known idle time emitted.
        return super().out(s,q,ticks,intervention,idle,elapsed)
    def workspace(self,s,q,k,elapsed=0):
        b,n,d=q.shape
        return self.m.think(self.m.begin_query(self.repeat(s,n),q.reshape(-1,d),elapsed_active_time=elapsed),k)
    def intervene(self,s,q,k,how,at,donor=None):
        b,n,d=q.shape
        qs=self.m.begin_query(self.repeat(s,n),q.reshape(-1,d),elapsed_active_time=0)
        x=self.m.think(qs,k,intervention=how,intervene_at=at,donor=donor)
        return self.m.readout(x).detach().cpu().numpy().reshape(b,n,-1)
    def read(self,qs,b,n):
        return self.m.readout(qs).detach().cpu().numpy().reshape(b,n,-1)

def condition_g35(m,secret,c,n,k):
    label,family,nents,distractors,nv=c
    group="G35-F04-paired" if label.startswith("F04_") and family=="F04" else "G35-"+label
    ws=[(*sample_history("confirm",world_seed(secret,group,i),family,nents,distractors=distractors,nvalues=nv),
          world_seed(secret,group,i,"query")) for i in range(n)]
    pools=collections.defaultdict(list)
    for i,(h,t,qs) in enumerate(ws):pools[len(h.events)].append(i)
    rows=[];statebytes=0
    for idxs in pools.values():
      for start in range(0,len(idxs),32):
        ids=idxs[start:start+32];chunk=[ws[i] for i in ids];x=np.stack([h.events for h,t,qs in chunk])
        s=m.encode(x);statebytes=m.statebytes(s,len(x))
        # For idle: all controlled state advancements occur BEFORE generating q.
        # This includes clock-only original state, frozen model executes all steps
        # and discards its updates, and orthogonal elapsed/tick axes.
        with m.t.no_grad():
            idle_states={}
            if m.family=="idle":
                for e,ticks in [(16,j) for j in (0,1,2,4,8,16)]+[(e,4) for e in (0,1,4,16,32)]:
                    idle_states[e,ticks]=m.m.advance(s,e,ticks)
                frozen=m.m.advance(s,16,4,freeze=True)
            # Whole alternative history encoded before q for same-q state donor.
            sp=m.encode(np.stack([rotate_visible(h.events,nv) for h,t,qs in chunk]))
            queries=[sample_queries(h,t,qs,n=max(4,nents)) for h,t,qs in chunk]
            q=np.stack([z.features for z in queries]);y=np.stack([z.labels for z in queries]);b,nq=q.shape[:2]
            if m.family=="idle":
                z={"base":m.out(idle_states[16,4],q,elapsed=16),
                   "clock_only":m.out(s,q,elapsed=16),"frozen":m.out(frozen,q,elapsed=16),
                   "zero":m.out(m.zero(s),q,elapsed=16),"pair":m.out(m.m.advance(sp,16,4),q,elapsed=16)}
                for (e,ticks),ss in idle_states.items():z[f"idle_e{e}_k{ticks}"]=m.out(ss,q,elapsed=e)
            else:
                z={"base":m.out(s,q,k),"zero":m.out(m.zero(s),q,k),"pair":m.out(sp,q,k)}
                if m.family!="shallow":
                    for tick in (0,1,2,4,8,16):
                        if tick<=m.m.max_ticks:z[f"tick{tick}"]=m.out(s,q,tick)
                    z["frozen"]=m.intervene(s,q,k,"freeze",0)
                    z["clear"]=m.intervene(s,q,k,"clear",k)
                    z["shuffle"]=m.intervene(s,q,k,"shuffle",k)
                    donor=m.workspace(sp,q,k).workspace
                    z["swap_workspace_final"]=m.intervene(s,q,k,"swap",k,donor)
                    mid=k//2
                    donor_mid=m.workspace(sp,q,mid).workspace
                    z["swap_workspace_mid"]=m.intervene(s,q,k,"swap",mid,donor_mid)
            # Raw state-independent B2 check and actual query-conditioned outputs.
            for j,(h,t,qs) in enumerate(chunk):
                qr=queries[j];b2=[int(oracle(h.events,x,nv)) for x in q[j]]
                assert b2==y[j].tolist()
                alt=rotate_visible(h.events,nv)
                rows.append({"world":h.world,"gold":y[j].tolist(),"strata":qr.strata,
                    "pair_gold":[int(oracle(alt,x,nv)) for x in q[j]],"B2":b2,
                    "B1_last":[B1(h.events,x,nv) for x in q[j]],
                    "B1_first":[B1(h.events,x,nv,"first") for x in q[j]],"B1_majority":[B1(h.events,x,nv,"majority") for x in q[j]],
                    "logits":{name:np.asarray(v[j],np.float32).tolist() for name,v in z.items()}})
    order={h.world:i for i,(h,t,qs) in enumerate(ws)};rows.sort(key=lambda r:order[r["world"]])
    metrics={k:summary(rows,k) for k in rows[0]["logits"] if k!="pair"}
    primary=np.array([np.mean(np.argmax(r["logits"]["base"],-1)==r["gold"]) for r in rows])
    for name in metrics:
        if name!="base":
            v=np.array([np.mean(np.argmax(r["logits"][name],-1)==r["gold"]) for r in rows])
            metrics[name]["base_minus_control"]={"delta":float((primary-v).mean()),"ci":bootci(primary-v)}
    b0=np.array([np.mean(np.asarray(r["gold"])!=UNKNOWN)/nv for r in rows])
    heur={"B0":{"accuracy":float(b0.mean()),"base_minus_B0_ci":bootci(primary-b0)}}
    for name in ("B1_last","B1_first","B1_majority"):
        x=np.array([np.mean(np.array(r[name])==r["gold"]) for r in rows]);heur[name]={"accuracy":float(x.mean()),"base_minus_B1_ci":bootci(primary-x)}
    return {"condition":label,"family":family,"n":n,"state_bytes":statebytes,"heuristics":heur,"summary":metrics,"raw":rows}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--candidate",required=True);p.add_argument("--candidate-sha256",required=True)
    p.add_argument("--family",choices=("recurrent","ff","shallow","idle"),required=True)
    p.add_argument("--seed",required=True);p.add_argument("--k",type=int,required=True)
    p.add_argument("--out",required=True);p.add_argument("--diagnostic",action="store_true")
    p.add_argument("--n",type=int,default=512)
    a=p.parse_args()
    if a.seed=="-":a.seed=sys.stdin.read().strip()
    commit=hashlib.sha256(a.seed.encode()).hexdigest()
    if not a.diagnostic:
        assert commit==(ROOT/"prereg/blind_seed_g35.sha256").read_text().strip()
        assert a.n==512 and hashfile(a.candidate)==a.candidate_sha256
        assert a.k==(8 if a.family in ("recurrent","ff") else 0)
    t0=time.perf_counter();m=G35Adapter(a.candidate,a.family);res=[]
    for c in CONDITIONS:
        # All primary advanced conditions and basic retention in same new G35
        # holdout; F07 ordinary rules retained separately, not G7 plastic gate.
        if a.family=="idle":
            if c[0] not in ("F01_clean","F01_gap8","F02_2","F02_4","F03","F04_0","F04_32","F05_comb","D03_comb","TRANSFER"):continue
        elif c[0] not in ("F01_clean","F01_gap4","F01_gap8","F02_2","F02_4","F03","F04_0","F04_32","F02_8OOD","F04_lengthOOD","F05_iid","F05_comb","F05_depth","F06","D01","D02","D02_rule","D03","D03_comb","TRANSFER","F07"):continue
        row=condition_g35(m,a.seed,c,a.n,a.k);res.append(row);print(c[0],row["summary"]["base"]["accuracy"],flush=True)
    data={"stage":"g35","candidate":a.candidate,"sha256":hashfile(a.candidate),"family":a.family,"k":a.k,"seed_commitment":commit,"diagnostic":a.diagnostic,
          "parameters":m.params(),"wall_seconds":time.perf_counter()-t0,"cpu_seconds":time.process_time(),"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"conditions":res}
    Path(a.out).write_text(json.dumps(data,allow_nan=False))
if __name__=="__main__":main()
