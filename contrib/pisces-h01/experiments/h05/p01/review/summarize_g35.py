"""Paired gate evaluation for locked advanced variants. No tuning."""
import argparse,json
from pathlib import Path
import numpy as np
from summarize_g12 import ci,conv
def pairs(rows,key="base"):
    return np.array([conv(r,key) for r in rows])
def aligned(a,b):
    return [(r["world"],r["gold"]) for r in a]==[(r["world"],r["gold"]) for r in b]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--directory",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args();root=Path(a.directory)
    allrows={}
    for v in ("recurrent","ff","shallow","idle"):
        for s in (11,23,47):
            x=root/f"{v}-s{s}.json"
            if x.exists():
                d=json.loads(x.read_text())
                allrows[(v,s)]={r["condition"]:r for r in d["conditions"]}
    seeds=(11,23,47)
    complete={v:all((v,s) in allrows for s in seeds) for v in ("recurrent","ff","shallow","idle")}
    def within(v,cond,key1,key2):
        ds=[]
        for s in seeds:
            rr=allrows[(v,s)][cond]["raw"];ds.append(pairs(rr,key1)-pairs(rr,key2))
        x=np.array(ds);return {"per_seed":x.mean(1).tolist(),"mean":float(x.mean()),"paired_world_ci":ci(x.mean(0))}
    def cross(v,w,cond):
        ds=[]
        for s in seeds:
            x=allrows[(v,s)][cond]["raw"];y=allrows[(w,s)][cond]["raw"];assert aligned(x,y),(v,w,cond)
            ds.append(pairs(x)-pairs(y))
        x=np.array(ds);return {"per_seed":x.mean(1).tolist(),"mean":float(x.mean()),"paired_world_ci":ci(x.mean(0))}
    def pass_delta(d,allpositive=False):
        return d["mean"]>=.05 and d["paired_world_ci"][0]>0 and (not allpositive or min(d["per_seed"])>0)
    result={"complete":complete,"G3":"NOT_RUN","G4":"NOT_RUN","G5":"NOT_RUN","details":{}}
    if complete["recurrent"]:
        primary={c:within("recurrent",c,"base","tick0") for c in ("F05_comb","D03_comb","D02_rule")}
        result["details"]["recurrent_K8_vs0"]=primary
        for control in ("frozen","clear","shuffle","swap_workspace_final","swap_workspace_mid"):
            result["details"][f"recurrent_{control}"]={c:within("recurrent",c,"base",control) for c in ("F05_comb","D03_comb")}
        ret=[]
        for c in ("F01_clean","F02_2","F02_4","F03","F04_0","F04_32"):
            ret.append(within("recurrent",c,"base","tick0")["mean"])
        result["details"]["recurrent_basic_K8_minus0"]=ret
    if complete["recurrent"] and complete["ff"] and complete["shallow"]:
        result["details"]["recurrent_vs_ff"]={c:cross("recurrent","ff",c) for c in ("F05_comb","D03_comb","D02_rule")}
        result["details"]["recurrent_vs_shallow"]={c:cross("recurrent","shallow",c) for c in ("F05_comb","D03_comb","D02_rule")}
        # Additional candidate-specific anti-shortcut files; same filtered worlds.
        sub={}
        for v in ("recurrent","ff","shallow"):
          for s in seeds:
             f=root/f"{v}-strata-s{s}.json"
             if f.exists():
                rr=json.loads(f.read_text());assert rr["n"]==512
                sub[v,s]=rr["raw"]
        if len(sub)==9:
            ant={}
            for w in ("ff","shallow"):
                d=[]
                for s in seeds:
                    aa=sub["recurrent",s];bb=sub[w,s];assert aligned(aa,bb);d.append(pairs(aa)-pairs(bb))
                x=np.asarray(d);ant[w]={"per_seed":x.mean(1).tolist(),"mean":float(x.mean()),"paired_world_ci":ci(x.mean(0))}
            d=np.array([pairs(sub["recurrent",s])-pairs(sub["recurrent",s],"tick0") for s in seeds])
            ant["tick0"]={"per_seed":d.mean(1).tolist(),"mean":float(d.mean()),"paired_world_ci":ci(d.mean(0))}
            result["details"]["conditional_anti_shortcut_512"]=ant
            c3=all(pass_delta(result["details"][f"recurrent_vs_{v}"][c]) for v in ("ff","shallow") for c in ("F05_comb","D03_comb")) and all(pass_delta(ant[v]) for v in ("ff","shallow"))
            # Dynamic competence also needs unequivocally above chance/heuristic
            # in at least one solvable heldout dynamic condition across 3 seeds.
            dyn=all(all(allrows["recurrent",s][c]["heuristics"][v][name][0]>0 for s in seeds) for c in ("D03_comb",) for v,name in (("B0","base_minus_B0_ci"),("B1_last","base_minus_B1_ci"),("B1_first","base_minus_B1_ci"),("B1_majority","base_minus_B1_ci")))
            result["G3"]="PASS" if c3 and dyn else "FAIL"
            c4=all(pass_delta(result["details"]["recurrent_K8_vs0"][c],True) and pass_delta(result["details"]["recurrent_vs_ff"][c],True) for c in ("F05_comb","D03_comb")) and pass_delta(ant["tick0"],True) and pass_delta(ant["ff"],True)
            caus=all(result["details"]["recurrent_frozen"][c]["mean"]>0 and result["details"]["recurrent_shuffle"][c]["mean"]>0 for c in ("F05_comb","D03_comb"))
            result["G4"]="PASS" if c4 and caus and np.mean(result["details"]["recurrent_basic_K8_minus0"])>=-.05 else "FAIL"
        else:result["G3"]=result["G4"]="PARTIAL"
    elif any(complete[v] for v in ("recurrent","ff","shallow")):result["G3"]=result["G4"]="PARTIAL"
    if complete["idle"]:
        r={c:within("idle",c,"base","frozen") for c in ("F01_gap8","F02_4","F04_32","F05_comb","D03_comb")}
        result["details"]["idle_e16k4_vs_frozen"]=r
        result["G5"]="PASS" if any(pass_delta(v) for v in r.values()) else "FAIL"
        result["details"]["G5_limit"]="actual H02-only control not integrated; N04 remains PARTIAL even if local G5 meets gate"
    elif any(v=="idle" for v,s in allrows):result["G5"]="PARTIAL"
    Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!="details"},indent=2))
if __name__=="__main__":main()
