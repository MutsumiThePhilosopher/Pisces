"""Equivalent G12 multi-candidate evaluator, one shared oracle evaluation per world.
Every factual encoding for all fixed candidates precedes generation of future queries.
Stores gzip JSONL per candidate; every world/logit/gold preserved.
"""
import hashlib,json,argparse,collections,gzip,time,resource,sys
from pathlib import Path
import numpy as np
from confirm import *
from models.core import load_core
import torch
def adapter(p):
    obj=TorchAdapter.__new__(TorchAdapter);obj.t=torch;obj.m=load_core(p).eval();obj.kind="base"
    return obj
def evaluate(adapters,secret,cond,n):
    label,family,nents,dist,nv=cond
    group="F04-paired" if label.startswith("F04_") and family=="F04" else label
    worlds=[(*sample_history("confirm",world_seed(secret,group,i),family,nents,distractors=dist,nvalues=nv),world_seed(secret,group,i,"query")) for i in range(n)]
    groups=collections.defaultdict(list)
    for i,w in enumerate(worlds):groups[len(w[0].events)].append(i)
    rows={name:[] for name in adapters}; sizes={}
    pair=label in ("F02_2","F02_4","F03")
    for idxs in groups.values():
      for start in range(0,len(idxs),64):
        chunk=[worlds[i] for i in idxs[start:start+64]];x=np.stack([h.events for h,t,qs in chunk])
        alt=np.stack([rotate_visible(h.events,nv) for h,t,qs in chunk]) if pair else None
        states={name:(a.encode(x),a.encode(x[:,:1]),a.encode(alt) if pair else None) for name,a in adapters.items()}
        # Queries generated once after all independent history encodings.
        queries=[sample_queries(h,t,qs,n=max(4,nents)) for h,t,qs in chunk]
        q=np.stack([z.features for z in queries]);y=np.stack([z.labels for z in queries])
        target_alt=[];target_js=[];target_gold=[];common=[]
        for i,((h,t,qs),query_obj) in enumerate(zip(chunk,queries)):
            b2=[int(oracle(h.events,u,nv)) for u in q[i]];assert b2==y[i].tolist()
            common.append({"world":h.world,"gold":y[i].tolist(),"strata":query_obj.strata,
                "B0_chance_known":1/nv,"B1_last":[B1(h.events,u,nv) for u in q[i]],"B1_first":[B1(h.events,u,nv,"first") for u in q[i]],"B1_majority":[B1(h.events,u,nv,"majority") for u in q[i]],"B2":b2})
            if pair:
                common[-1]["pair_gold"]=[int(oracle(alt[i],u,nv)) for u in q[i]]
                found=None
                for j,qq in enumerate(query_obj.features):
                    z=target_last_write(h,qq)
                    if z is not None:
                        tg=[int(oracle(z,u,nv)) for u in q[i]]
                        assert tg[j]!=query_obj.labels[j]
                        assert all(tg[jj]==query_obj.labels[jj] for jj in range(len(tg)) if decode_query(q[i,jj])["entity"]!=decode_query(qq)["entity"])
                        found=(j,z,tg);break
                if found is None:target_js.append(-1);target_alt.append(h.events);target_gold.append(query_obj.labels.tolist())
                else:
                    j,z,tg=found;target_js.append(j);target_alt.append(z);target_gold.append(tg)
        for name,a in adapters.items():
            s,first,sp=states[name];sizes[name]=a.statebytes(s,len(x))
            logits={"base":a.out(s,q),"zero":a.out(a.zero(s),q),"freeze_after1":a.out(first,q)}
            if pair:
                logits["pair"]=a.out(sp,q);logits["swap"]=logits["pair"]
                yt=a.out(a.encode(np.stack(target_alt)),q)
            for i,d in enumerate(common):
                row={**d,"logits":{k:np.asarray(v[i],np.float32).tolist() for k,v in logits.items()}}
                if pair and target_js[i]>=0:row["target_pair"]={"j":target_js[i],"gold":target_gold[i],"logits":yt[i].tolist()}
                rows[name].append(row)
    order={w[0].world:i for i,w in enumerate(worlds)}
    for name,r in rows.items():
        r.sort(key=lambda d:order[d["world"]])
        # Same per-world metrics and causal interventions as original confirm.py.
        summaries={k:summary(r,k) for k in r[0]["logits"] if k!="pair"}
        base=np.array([np.mean(np.argmax(w["logits"]["base"],-1)==w["gold"]) for w in r])
        for k in summaries:
            if k!="base":summaries[k]["vs_base_ci"]=bootci([np.mean(np.argmax(w["logits"][k],-1)==w["gold"])-v for w,v in zip(r,base)])
        b1={}
        for k in ("B1_last","B1_first","B1_majority"):
            b=np.array([np.mean(np.array(w[k])==w["gold"]) for w in r]);b1[k]={"accuracy":float(b.mean()),"candidate_vs_B1_ci":bootci(base-b)}
        b0=np.array([np.mean(np.asarray(w["gold"])!=UNKNOWN)/nv for w in r])
        yield name,{"condition":label,"family":family,"state_bytes":sizes[name],"n":n,"B0_expected":{"accuracy":float(b0.mean()),"candidate_vs_B0_ci":bootci(base-b0),"conditional_known":1/nv},"B1":b1,"summary":summaries,"raw":r}
def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",required=True);p.add_argument("--registry-sha",required=True);p.add_argument("--seed",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    secret=sys.stdin.read().strip() if a.seed=="-" else a.seed
    commit=hashlib.sha256(secret.encode()).hexdigest();assert commit==(ROOT/"prereg/blind_seed_g12_torch.sha256").read_text().strip()
    assert hashfile(a.registry)==a.registry_sha
    reg=json.load(open(a.registry));out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);adapters={};meta={}
    if "groups" in reg:
        entries=[]
        for arch,g in reg["groups"].items():
            assert hashfile(ROOT/g["registry"])==g["sha256"]
            entries.extend({"arch":arch,**ent} for ent in g["candidates"])
    else:entries=reg["candidates"]
    for ent in entries:
        name=f'{ent["arch"]}-s{ent["seed"]}';path=ROOT/ent["path"]
        assert hashfile(path)==ent["sha256"];assert name not in adapters
        adapters[name]=adapter(path);meta[name]={"candidate":str(path),"sha256":ent["sha256"],"parameters":adapters[name].params(),"seed_commitment":commit,"registry_sha256":a.registry_sha,"kind":"base","k":0,"stage":"g12-torch","diagnostic":False}
    for name,m in meta.items():
        with gzip.open(out/f"{name}.jsonl.gz","xt",compresslevel=1) as f:f.write(json.dumps({"meta":m})+"\n")
    t=time.perf_counter()
    for c in CONDITIONS:
        if not c[0].startswith(("F01","F02","F03","F04")):continue
        for name,r in evaluate(adapters,secret,c,512):
            with gzip.open(out/f"{name}.jsonl.gz","at",compresslevel=1) as f:f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
            print(name,c[0],r["summary"]["base"]["accuracy"],flush=True)
    (out/"run.json").write_text(json.dumps({"seed_commitment":commit,"candidate_registry_sha256":a.registry_sha,"wall_seconds":time.perf_counter()-t,"cpu_seconds":time.process_time(),"peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"candidates":list(adapters)},indent=2))
if __name__=="__main__":main()
