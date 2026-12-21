import argparse,json,gzip,hashlib
from pathlib import Path
import numpy as np
from summarize_g12 import ci,conv
def load(p):
    with gzip.open(p,"rt") as f:
        meta=json.loads(next(f))["meta"];rows={r["condition"]:r for l in f if(r:=json.loads(l))}
    return meta,rows
def vector(rows,mode,maskkey="all",old=False):
    ys=np.array([r["old_gold"] if old else r["gold"] for r in rows]);p=np.array([np.argmax(r["logits"][mode],-1) for r in rows])
    if maskkey=="all":m=np.ones_like(ys,dtype=bool)
    elif maskkey=="untouched":m=~np.array([r["acted"] for r in rows],bool)
    else:m=np.array([r[maskkey] for r in rows],bool)
    good=m.sum(1)>0
    return ((p==ys)*m).sum(1)[good]/m.sum(1)[good],good,int(m.sum())
def metric(v):
    v=np.asarray(v);m=v.mean(0);return {"per_seed":v.mean(1).tolist(),"mean":float(m.mean()),"world_ci":ci(m),"n_worlds":len(m)}
def main():
    p=argparse.ArgumentParser();p.add_argument("--directory",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    root=Path(a.directory);data={};meta={}
    seeds=(11,23,47)
    for mode in ("state","x_control"):
        for s in seeds:meta[mode,s],data[mode,s]=load(root/f"{mode}-s{s}.jsonl.gz")
    out={"D01":"NOT_RUN","G1":"NOT_RUN","G2":"NOT_RUN","D01_details":{},"retention":{},"thresholds":"D01 >=85% each seed, all causal mean gains >=5pp with positive world CI, changed gain >=5pp and all signs positive; not original PS gate"}
    for st in ("all","changed","acted","untouched"):
        z={}
        for s in seeds:
            x=data["state",s]["D01"]["raw"];y=data["x_control",s]["D01"]["raw"]
            ref=data["state",11]["D01"]["raw"]
            for k in ("world","gold","old_gold","acted","changed"):
                assert [w[k] for w in x]==[w[k] for w in y]==[w[k] for w in ref]
            av,mask,n=vector(x,"intact",st);b,_,_=vector(y,"intact",st)
            d={"state":av,"x_control":b,"gain_vs_x_control":av-b}
            for ctrl in ("zero","x_control","swap"):
                p,_,_=vector(x,ctrl,st);d["state_"+ctrl]=p;d["gain_vs_"+ctrl+"_intervention"]=av-p
            if st=="changed":d["obsolete_old_value_rate"]=vector(x,"intact",st,old=True)[0]
            for k,v in d.items():z.setdefault(k,[]).append(v)
        out["D01_details"][st]={k:metric(v) for k,v in z.items()};out["D01_details"][st]["eligible_queries_per_seed"]=n
    D=out["D01_details"];primary=D["all"];changed=D["changed"]
    def good(d):return d["mean"]>=.05 and min(d["per_seed"])>0 and d["world_ci"][0]>0
    out["D01"]="PASS" if min(primary["state"]["per_seed"])>=.85 and all(good(primary[k]) for k in ("gain_vs_x_control","gain_vs_zero_intervention","gain_vs_swap_intervention")) and good(changed["gain_vs_x_control"]) else "FAIL"
    for m in ("state","x_control"):
        ret={}
        for c in data[m,11]:
            if c in ("D01","value_after_links","value_after_rules","rules_after_transitions"):continue
            rr=[data[m,s][c] for s in seeds]
            ret[c]={"accuracy":[v["summary"]["base"]["accuracy"] for v in rr],"nonlast":[v["summary"]["base"]["nonlast"] for v in rr],"pair":[v["summary"]["base"]["pair_both"] for v in rr],"target":[v["summary"]["base"]["target_pair_both"] for v in rr],"swap":[v["summary"].get("swap",{}).get("accuracy") for v in rr],"zero":[v["summary"]["zero"]["accuracy"] for v in rr]}
        g1=all(min(ret[c]["accuracy"])>=.98 for c in ("F01_clean","F01_gap4","F01_gap8")) and all(min(ret[c]["accuracy"])>=.90 for c in ("F02_2","F02_4","F03"))
        for c in ("F02_2","F02_4"):
            g1=g1 and min(ret[c]["nonlast"])>=.85 and min(ret[c]["pair"])>=.8 and min(ret[c]["target"])>=.8 and all(a>b and a>z for a,b,z in zip(ret[c]["accuracy"],ret[c]["swap"],ret[c]["zero"]))
        g1=g1 and min(ret["F03"]["pair"])>=.8
        ds=[]
        for s in seeds:
            a0=data[m,s]["F04_0"]["raw"];a32=data[m,s]["F04_32"]["raw"]
            assert [(x["world"],x["gold"]) for x in a0]==[(x["world"],x["gold"]) for x in a32]
            ds.append([conv(b)-conv(a) for a,b in zip(a0,a32)])
        interference=metric(ds);g2=g1 and min(interference["per_seed"])>=-.1 and np.mean(ret["F02_8OOD"]["accuracy"])>=.85
        out["retention"][m]={"conditions":ret,"G1":"PASS" if g1 else "FAIL","G2":"PASS" if g2 else "FAIL","F04_32_minus_0":interference}
    out["G1"]=out["retention"]["state"]["G1"];out["G2"]=out["retention"]["state"]["G2"]
    out["mixed_retention"]={}
    for task in ("value_after_links","value_after_rules","rules_after_transitions"):
        x={}
        for s in seeds:
            rr=data["state",s][task]["raw"];cc=data["x_control",s][task]["raw"];ref=data["state",11][task]["raw"]
            for k in ("world","gold","query_sha256"):
                assert [w[k] for w in rr]==[w[k] for w in cc]==[w[k] for w in ref]
            def pred(rows,k):return np.array([np.argmax(w["logits"][k],-1)==w["gold"] for w in rows])
            sb=pred(rr,"before");sa=pred(rr,"after");cb=pred(cc,"before");ca=pred(cc,"after")
            v={"state_before":sb.mean(1),"state_after":sa.mean(1),"control_before":cb.mean(1),"control_after":ca.mean(1),"state_both":(sb&sa).mean(1),"control_both":(cb&ca).mean(1),"state_retention_delta":sa.mean(1)-sb.mean(1),"control_retention_delta":ca.mean(1)-cb.mean(1),"state_after_minus_control":sa.mean(1)-ca.mean(1)}
            for k,z in v.items():x.setdefault(k,[]).append(z)
        out["mixed_retention"][task]={k:metric(v) for k,v in x.items()}
    primary_mixed=out["mixed_retention"]["value_after_links"]
    out["MIXED"]="PASS" if min(primary_mixed["state_after"]["per_seed"])>=.85 and min(primary_mixed["state_after_minus_control"]["per_seed"])>=-.05 else "FAIL"
    Path(a.out).write_text(json.dumps(out,indent=2));print(json.dumps({k:out[k] for k in ("D01","G1","G2","MIXED","D01_details","mixed_retention")},indent=2))
    if all(out[k]=="PASS" for k in ("D01","G1","G2","MIXED")):
        for s in seeds:
            d={"G1":"PASS","G2":"PASS","D01":"PASS","MIXED":"PASS","foundation_sha256":meta["state",s]["sha256"],"summary_sha256":hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}
            (root/f"gate-seed{s}.json").write_text(json.dumps(d,indent=2))
if __name__=="__main__":main()
