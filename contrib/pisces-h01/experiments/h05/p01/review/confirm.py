"""Independent blind evaluator. Candidate weights/config locked before secret reveal.
No training. Only synthetic public-slot event arrays flow to model.
"""
import argparse,json,hashlib,sys,time,collections,math,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from p01_data import *
CONDITIONS=[
("F01_clean","F01",1,0,4),("F01_gap4","F01",1,4,4),("F01_gap8","F01",1,8,4),
("F02_2","F02",2,0,4),("F02_4","F02",4,0,4),("F03","F03",4,0,4),
("F04_0","F04",4,0,4),("F04_4","F04",4,4,4),("F04_8","F04",4,8,4),("F04_16","F04",4,16,4),("F04_32","F04",4,32,4),
("F02_8OOD","F02",8,0,4),("F04_lengthOOD","F04_LENGTH",4,40,4),
("F05_iid","F05",4,0,4),("F05_comb","F05_COMB",4,0,4),("F05_depth","F05_DEPTH",6,0,4),("F06","F06",4,0,4),
("D01","D01",4,0,4),("D02","D02",4,0,4),("D02_rule","D02_RULE",4,0,4),("D03","D03",4,0,4),("D03_comb","D03_COMB",4,0,4),
("TRANSFER","TRANSFER",4,0,4),("F07","F07",4,0,4)]
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def world_seed(secret,group,i,domain="history"):
    # Exact byte string format locked here. No future query bits in history seed.
    return int.from_bytes(hashlib.sha256(f"{secret}:{group}:{i}:{domain}".encode()).digest()[:8],"big")
def softmax(x):
    x=x-x.max(axis=-1,keepdims=True);p=np.exp(x);return p/p.sum(axis=-1,keepdims=True)
class TorchAdapter:
    def __init__(self,p,kind):
        import torch
        self.t=torch;torch.set_num_threads(1);torch.set_num_interop_threads(1)
        if kind=="deliberation":
            from models.deliberation import load_deliberation
            self.m=load_deliberation(p).eval()
        else:
            from models.core import load_core
            self.m=load_core(p).eval()
        self.kind=kind
    def encode(self,x):
        # Equal-length bucket required: no padding events can reach model.
        assert np.all(np.any(x!=0,axis=-1)), "unexpected padding row"
        with self.t.no_grad():
            s=self.m.initialize(batch=len(x))
            for e in x.transpose(1,0,2):s=self.m.observe(s,e)
        return s
    def repeat(self,s,n):
        return {k:v.repeat_interleave(n,dim=0) for k,v in s.items()}
    def out(self,s,q,ticks=0,intervention="none",idle=0,elapsed=4):
        b,n,d=q.shape
        with self.t.no_grad():
            if idle:s=self.m.advance(s,elapsed,idle)
            t=self.repeat(s,n); q=q.reshape(-1,d)
            if self.kind=="deliberation":
                qs=self.m.begin_query(t,q,elapsed_active_time=elapsed)
                qs=self.m.think(qs,ticks,intervention=intervention,intervene_at=0)
                y=self.m.readout(qs)
            else:y=self.m.readout_tensor(t,q)
            return y.detach().cpu().numpy().reshape(b,n,-1)
    def zero(self,s):return {k:self.t.zeros_like(v) for k,v in s.items()}
    def params(self):return sum(p.numel() for p in self.m.parameters())
    def statebytes(self,s,n):return sum(v.numel()*v.element_size() for v in s.values())//n
class NumpyAdapter:
    def __init__(self,p,kind):
        from numpy_backup.matrix import Matrix
        with np.load(p,allow_pickle=False) as x:
            self.m=Matrix(K=x["ke"].shape[1],V=x["ve"].shape[1])
            self.m.p={k:x[k].copy() for k in self.m.p}
        self.kind=kind
    def encode(self,x):return self.m.encode(x)[0]
    def out(self,s,q,**kwargs):return self.m.read(s,q)
    def zero(self,s):return np.zeros_like(s)
    def params(self):return sum(v.size for v in self.m.p.values())
    def statebytes(self,s,n):return s.nbytes//n

def rotate_visible(events,nvalues):
    z=events.copy()
    for a in z:
        d=decode_event(a)
        if d["op"] in ("SET","REVISE","OBSERVATION"):
            old=d["value"];a[VALUE]=0;a[VALUE.start+(old+1)%nvalues]=1
    return z

def target_last_write(h,q):
    # Evaluator intervention; the model only receives changed event stream.
    d=decode_query(q)
    if d["op"]!="VALUE":return None
    z=h.events.copy();e=d["entity"]
    for i in range(len(z)-1,-1,-1):
        a=decode_event(z[i])
        if a["entity"]!=e:continue
        if a["op"]=="MISSING":return None
        if a["op"] in ("SET","REVISE","OBSERVATION"):
            z[i,VALUE]=0;z[i,VALUE.start+(a["value"]+1)%h.nvalues]=1;return z
    return None

def bootci(deltas,seed=716,n=1000):
    x=np.asarray(deltas,np.float64)
    if not len(x):return [None,None]
    idx=np.random.default_rng(seed).integers(len(x),size=(n,len(x)))
    p=x[idx].mean(-1)
    return np.quantile(p,[.025,.975]).tolist()

def summary(rows,key="base"):
    hits=[];nonlast=[];dist=[];pairs=[];targets=[];others=[];nll=[];brier=[];unknown=[];known=[];contrast=[];preds=[]
    for w in rows:
        y=np.array(w["gold"]); z=np.array(w["logits"][key]);pr=z.argmax(-1);ok=pr==y
        p=softmax(z);hits.append(float(ok.mean()));nll.append(float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-30)).mean()))
        brier.append(float(np.square(p-np.eye(NCLASS)[y]).sum(-1).mean()))
        sr=w["strata"]
        for j,d in enumerate(sr):
            if d["nonlast"]:nonlast.append(bool(ok[j]))
            if d["distinguishing"]:dist.append(bool(ok[j]))
            (unknown if d["unknown"] else known).append(bool(ok[j]))
        if key=="base" and "pair_gold" in w:
            yp=np.asarray(w["pair_gold"]); pp=np.asarray(w["logits"]["pair"]).argmax(-1);mask=(yp!=y)&(yp!=UNKNOWN)&(y!=UNKNOWN)
            if mask.any():pairs.append(float((ok[mask]&(pp[mask]==yp[mask])).mean()))
        if key=="base" and "target_pair" in w:
            tr=w["target_pair"];targets.append(float(ok[tr["j"]] and np.argmax(tr["logits"][tr["j"]])==tr["gold"][tr["j"]]))
            mask=np.array([d["entity"]!=w["strata"][tr["j"]]["entity"] for d in w["strata"]]);others.extend([bool(a) for a in np.asarray(tr["logits"]).argmax(-1)[mask]==y[mask]])
    def mean(x):return float(np.mean(x)) if len(x) else None
    return {"worlds":len(rows),"accuracy":mean(hits),"accuracy_ci":bootci(hits),"nonlast":mean(nonlast),"nonlast_n":len(nonlast),"distinguishing":mean(dist),"distinguishing_n":len(dist),"pair_both":mean(pairs),"pair_worlds":len(pairs),"target_pair_both":mean(targets),"target_worlds":len(targets),"target_unchanged_other_accuracy":mean(others),"known_accuracy":mean(known),"unknown_accuracy":mean(unknown),"nll":mean(nll),"brier":mean(brier)}

def condition(adapter,secret,cond,n,k,extra=False):
    label,family,nents,dist,nv=cond;group="F04-paired" if label.startswith("F04_") and family=="F04" else label
    worlds=[]
    for i in range(n):
        h,t=sample_history("confirm",world_seed(secret,group,i),family,nents,distractors=dist,nvalues=nv)
        worlds.append((h,t,world_seed(secret,group,i,"query")))
    groups=collections.defaultdict(list)
    for i,w in enumerate(worlds):groups[len(w[0].events)].append(i)
    result=[];statebytes=0
    for length,idxs in groups.items():
      for start in range(0,len(idxs),64):
        ids=idxs[start:start+64];chunk=[worlds[i] for i in ids];x=np.stack([h.events for h,t,qs in chunk])
        s=adapter.encode(x);statebytes=adapter.statebytes(s,len(x))
        pair=(label in ("F02_2","F02_4","F03"))
        # Encode rotated alternative before future q is constructed.
        sp=adapter.encode(np.stack([rotate_visible(h.events,nv) for h,t,qs in chunk])) if pair else None
        queries=[sample_queries(h,t,qs,n=max(4,nents)) for h,t,qs in chunk]
        q=np.stack([z.features for z in queries]); y=np.stack([z.labels for z in queries])
        logits={"base":adapter.out(s,q,ticks=k),"zero":adapter.out(adapter.zero(s),q,ticks=k)}
        if pair:
            logits["pair"]=adapter.out(sp,q,ticks=k)
            logits["swap"]=logits["pair"] # alt history state, original query and original gold assess wrong-state decline
        logits["freeze_after1"]=adapter.out(adapter.encode(x[:,:1]),q,ticks=k)
        if extra and adapter.kind=="deliberation":
            for tick in (0,1,2,4,8,16):
                logits[f"tick{tick}"]=adapter.out(s,q,ticks=tick)
            logits["freeze"]=adapter.out(s,q,ticks=k,intervention="freeze")
            logits["shuffle"]=adapter.out(s,q,ticks=k,intervention="shuffle")
            logits["idle4"]=adapter.out(s,q,ticks=k,idle=4,elapsed=4)
            logits["idle8"]=adapter.out(s,q,ticks=k,idle=8,elapsed=4)
            logits["idle_time8"]=adapter.out(s,q,ticks=k,idle=4,elapsed=8)
        # A separate targeted intervention on first query whose entity known;
        # model gets altered history alone, then same current query.
        target_alt=[];target_js=[];target_gold=[]
        if pair:
            for hq,query_obj in zip(chunk,queries):
                h=hq[0];found=None
                for j,qq in enumerate(query_obj.features):
                    z=target_last_write(h,qq)
                    if z is not None:
                        tg=[int(oracle(z,u,nv)) for u in query_obj.features]
                        assert tg[j]!=int(query_obj.labels[j])
                        for jj in range(len(tg)):
                            if decode_query(query_obj.features[jj])["entity"]!=decode_query(qq)["entity"]:
                                assert tg[jj]==query_obj.labels[jj]
                        found=(j,z,tg);break
                if found is None:target_js.append(-1);target_alt.append(h.events);target_gold.append(query_obj.labels.tolist())
                else:j,z,tg=found;target_js.append(j);target_alt.append(z);target_gold.append(tg)
            st=adapter.encode(np.stack(target_alt));yt=adapter.out(st,q,ticks=k)
        for local,(h,t,qs) in enumerate(chunk):
            query_obj=queries[local]
            b2=[int(oracle(h.events,u,nv)) for u in q[local]];assert b2==y[local].tolist()
            row={"world":h.world,"gold":y[local].tolist(),"strata":query_obj.strata,
                "logits":{k:np.asarray(v[local],np.float32).tolist() for k,v in logits.items()},
                "B0_chance_known":1/nv,"B1_last":[B1(h.events,u,nv) for u in q[local]],"B1_first":[B1(h.events,u,nv,"first") for u in q[local]],"B1_majority":[B1(h.events,u,nv,"majority") for u in q[local]],"B2":b2}
            if pair:
                row["pair_gold"]=[int(oracle(rotate_visible(h.events,nv),u,nv)) for u in q[local]]
                if target_js[local]>=0:row["target_pair"]={"j":target_js[local],"gold":target_gold[local],"logits":yt[local].tolist()}
            result.append(row)
    # restore canonical seed order after grouping varying history length
    order={w[0].world:i for i,w in enumerate(worlds)};result.sort(key=lambda r:order[r["world"]])
    summarys={k:summary(result,k) for k in result[0]["logits"] if k!="pair"}
    for k in result[0]["logits"]:
        if k in ("base","pair"):continue
        d=[np.mean(np.argmax(w["logits"][k],-1)==w["gold"])-np.mean(np.argmax(w["logits"]["base"],-1)==w["gold"]) for w in result]
        summarys[k]["vs_base_ci"]=bootci(d)
    b1={}
    for k in ("B1_last","B1_first","B1_majority"):
        b=np.array([np.mean(np.array(w[k])==w["gold"]) for w in result])
        d=[np.mean(np.argmax(w["logits"]["base"],-1)==w["gold"])-v for w,v in zip(result,b)]
        b1[k]={"accuracy":float(b.mean()),"candidate_vs_B1_ci":bootci(d)}
    b0=np.array([np.mean(np.asarray(w["gold"])!=UNKNOWN)/nv for w in result])
    d0=[np.mean(np.argmax(w["logits"]["base"],-1)==w["gold"])-v for w,v in zip(result,b0)]
    return {"condition":label,"family":family,"state_bytes":statebytes,"n":n,"B0_expected":{"accuracy":float(b0.mean()),"candidate_vs_B0_ci":bootci(d0),"conditional_known":1/nv},"B1":b1,"summary":summarys,"raw":result}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--candidate",required=True);ap.add_argument("--kind",choices=("base","deliberation","numpy"),required=True)
    ap.add_argument("--candidate-sha256",required=True);ap.add_argument("--seed",required=True);ap.add_argument("--n",default=512,type=int);ap.add_argument("--k",type=int,default=0)
    ap.add_argument("--conditions",nargs="*",default=None);ap.add_argument("--out",required=True);ap.add_argument("--diagnostic",action="store_true");ap.add_argument("--stage",choices=("g12","g35","g67"),default="g12")
    a=ap.parse_args()
    if a.seed=="-":a.seed=sys.stdin.read().strip()
    stage_names={"g12":{c[0] for c in CONDITIONS if c[0].startswith(("F01","F02","F03","F04"))},"g35":{c[0] for c in CONDITIONS if not c[0].startswith(("F01","F02","F03","F04","F07"))},"g67":{"F07","F04_0","F04_32","F04_lengthOOD"}}
    if not a.diagnostic:
        commit={"g12":"blind_seed.sha256","g35":"blind_seed_g35.sha256","g67":"blind_seed_g67.sha256"}[a.stage]
        assert hashlib.sha256(a.seed.encode()).hexdigest()==(ROOT/"prereg"/commit).read_text().strip()
        if a.conditions is not None:assert set(a.conditions)<=stage_names[a.stage]
        assert a.n==512
        assert hashfile(a.candidate)==a.candidate_sha256
    cls=NumpyAdapter if a.kind=="numpy" else TorchAdapter
    t=time.perf_counter();m=cls(a.candidate,a.kind)
    selected=[c for c in CONDITIONS if (a.diagnostic or c[0] in stage_names[a.stage]) and (a.conditions is None or c[0] in a.conditions)]
    results=[]
    for c in selected:
        r=condition(m,a.seed,c,a.n,a.k,a.kind=="deliberation");results.append(r)
        print(c[0],r["summary"]["base"]["accuracy"],flush=True)
    data={"candidate":str(a.candidate),"sha256":hashfile(a.candidate),"kind":a.kind,"k":a.k,"seed_commitment":hashlib.sha256(a.seed.encode()).hexdigest(),"diagnostic":a.diagnostic,"stage":a.stage,"parameters":m.params(),"wall_seconds":time.perf_counter()-t,"conditions":results}
    Path(a.out).write_text(json.dumps(data,allow_nan=False))
if __name__=="__main__":main()
