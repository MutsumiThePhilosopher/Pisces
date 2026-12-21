"""Read losslessly compressed blind raw records one model at a time."""
import argparse,gzip,json,hashlib
from pathlib import Path
import numpy as np
from summarize_g12 import ci
def read(p):
    with gzip.open(p,"rt") as f:d=json.load(f)
    rows=d.get("conditions", [{"condition":"conditional","raw":d["raw"],"summary":d["summary"]}] if "raw" in d else [])
    out={}
    for r in rows:
        raw=r["raw"]
        keys=raw[0]["logits"].keys()
        y=np.array([w["gold"] for w in raw]);xs={k:np.array([np.mean(np.argmax(w["logits"][k],-1)==w["gold"]) for w in raw]) for k in keys}
        out[r["condition"]]={"worlds":[w["world"] for w in raw],"gold":y,"acc":xs,"summary":r["summary"],"heuristics":r.get("heuristics"),"state_bytes":r.get("state_bytes"),"n":len(raw)}
    return out, {k:v for k,v in d.items() if k not in ("conditions","raw","rejected","summary")}
def main():
 p=argparse.ArgumentParser();p.add_argument("--directory",required=True);p.add_argument("--out",required=True);a=p.parse_args()
 root=Path(a.directory);data={};manifest={}
 for f in sorted(root.glob("*.json.gz")):
    key=f.name.removesuffix(".json.gz");data[key],manifest[key]=read(f)
 seeds=(11,23,47);families=("recurrent","ff","shallow","idle")
 out={"candidates":manifest,"absolute":{},"comparisons":{},"G3":"NOT_RUN","G4":"NOT_RUN","G5":"NOT_RUN","scope":"World-paired bootstrap 10000 draws, seeds share worlds; gzip preserves original raw logits"}
 def group(f):return [data[f"{f}-s{s}"] for s in seeds]
 def complete(f):return all(f"{f}-s{s}" in data for s in seeds)
 def diff(f,c,k="base",other=None,otherkey="base"):
    x=group(f);y=group(other or f);ds=[]
    for v,w in zip(x,y):
        A=v[c];B=w[c];assert A["worlds"]==B["worlds"] and np.array_equal(A["gold"],B["gold"])
        ds.append(A["acc"][k]-B["acc"][otherkey])
    d=np.array(ds);m=d.mean(0)
    return {"delta_each_seed":d.mean(1).tolist(),"delta_mean":float(m.mean()),"world_ci":ci(m)}
 def passed(d,allseeds=False):return d["delta_mean"]>=.05 and d["world_ci"][0]>0 and (not allseeds or min(d["delta_each_seed"])>0)
 for f in families+("recurrent-strata","ff-strata","shallow-strata"):
    if not complete(f):continue
    gg=group(f);out["absolute"][f]={}
    for c in gg[0]:
        x=[d[c] for d in gg];metrics={}
        for k in x[0]["acc"]:
            v=np.array([d["acc"][k] for d in x]);metrics[k]={"each_seed":v.mean(1).tolist(),"mean":float(v.mean()),"world_ci":ci(v.mean(0)) if k=="base" else None}
        out["absolute"][f][c]={"n":x[0]["n"],"state_bytes":x[0]["state_bytes"],"metrics":metrics,"heuristics_per_seed":[d["heuristics"] for d in x],"base_summaries":[d["summary"]["base"] for d in x]}
 if complete("recurrent"):
    for c in ("F01_clean","F02_2","F02_4","F03","F04_0","F04_32","F05_comb","D03_comb","D02_rule","TRANSFER"):
        out["comparisons"][f"{c}:K8_minus_K0"]=diff("recurrent",c,"base",otherkey="tick0")
        for k in ("frozen","clear","shuffle","swap_workspace_final","swap_workspace_mid"):
            out["comparisons"][f"{c}:K8_minus_{k}"]=diff("recurrent",c,"base",otherkey=k)
    out["G3"]=out["G4"]="PARTIAL"
 if all(complete(f) for f in families[:3]+("recurrent-strata","ff-strata","shallow-strata")):
    C=out["comparisons"];conds=("F05_comb","D03_comb","D02_rule")
    for c in conds:
        for other in ("ff","shallow"):C[f"{c}:recurrent_minus_{other}"]=diff("recurrent",c,other=other)
        C[f"{c}:recurrent_minus_zero"]=diff("recurrent",c,otherkey="zero")
    for other in ("ff","shallow"):C[f"conditional:recurrent_minus_{other}"]=diff("recurrent-strata","conditional",other=f"{other}-strata")
    C["conditional:K8_minus_K0"]=diff("recurrent-strata","conditional",otherkey="tick0")
    dynamic="D03_comb"
    # Locked D03 combination primary dynamic; D02 rule separately secondary.
    dyn=all(r[dynamic]["heuristics"][v][k][0]>0 for r in group("recurrent") for v,k in (("B0","base_minus_B0_ci"),("B1_last","base_minus_B1_ci"),("B1_first","base_minus_B1_ci"),("B1_majority","base_minus_B1_ci"))) and C[f"{dynamic}:recurrent_minus_zero"]["world_ci"][0]>0
    out["G3"]="PASS" if dyn and all(passed(C[f"{c}:recurrent_minus_{v}"]) for c in ("F05_comb",dynamic,"conditional") for v in ("ff","shallow")) else "FAIL"
    main=all(passed(C[f"{c}:K8_minus_K0"],True) and passed(C[f"{c}:recurrent_minus_ff"],True) for c in ("F05_comb",dynamic,"conditional"))
    caus=all(C[f"{c}:K8_minus_{k}"]["delta_mean"]>0 for c in ("F05_comb",dynamic) for k in ("frozen","shuffle"))
    retention=np.mean([C[f"{c}:K8_minus_K0"]["delta_mean"] for c in ("F01_clean","F02_2","F02_4","F03","F04_0","F04_32")])
    out["G4"]="PASS" if main and caus and retention>=-.05 else "FAIL";out["basic_mean_retention_K8_minus0"]=float(retention)
 if complete("idle"):
    for c in ("F01_gap8","F02_4","F04_32","F05_comb","D03_comb"):
        for k in ("frozen","clock_only"):out["comparisons"][f"{c}:idle_minus_{k}"]=diff("idle",c,otherkey=k)
    out["G5"]="PASS" if any(passed(out["comparisons"][f"{c}:idle_minus_frozen"]) and passed(out["comparisons"][f"{c}:idle_minus_clock_only"]) for c in ("F01_gap8","F02_4","F04_32","F05_comb","D03_comb")) else "FAIL"
    out["G5_limitation"]="No actual H02 control integrated; full N04 PARTIAL even if local G5 passes"
 Path(a.out).write_text(json.dumps(out,indent=2));print({k:out[k] for k in ("G3","G4","G5")})
if __name__=="__main__":main()
