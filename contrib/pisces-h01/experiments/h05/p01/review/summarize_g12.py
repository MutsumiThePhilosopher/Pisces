"""Cross-seed G12 blinded confirmation summary: world-level paired CIs."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
def ci(x,draw=10000):
    x=np.asarray(x,float);rng=np.random.default_rng(716)
    # Chunk bootstrap to bound active RSS.
    samples=[]
    for i in range(0,draw,500):
        ids=rng.integers(len(x),size=(min(500,draw-i),len(x)));samples.extend(x[ids].mean(1).tolist())
    return np.quantile(samples,[.025,.975]).tolist()

def conv(r,key="base"):
    return np.mean(np.argmax(np.asarray(r["logits"][key]),-1)==np.asarray(r["gold"]))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--prefix",default="B5");ap.add_argument("--directory",default="results/confirm_g12");ap.add_argument("--out",default="results/confirm_g12/G12_SUMMARY.json");a=ap.parse_args()
    p=Path(a.directory);d={s:json.load(open(p/f"{a.prefix}-s{s}.json")) for s in (11,23,47)};cond={s:{v["condition"]:v for v in z["conditions"]} for s,z in d.items()}
    out={"candidate_hashes":{str(s):d[s]["sha256"] for s in d},"seed_commitment":d[11]["seed_commitment"],"conditions":{}}
    for c in cond[11]:
        r=[cond[s][c] for s in d];x=[v["summary"]["base"] for v in r]
        for v in r[1:]:
            assert [z["world"] for z in v["raw"]]==[z["world"] for z in r[0]["raw"]]
        pooled=np.array([[conv(q) for q in v["raw"]] for v in r]).mean(0)
        out["conditions"][c]={"accuracy_per_seed":[v["accuracy"] for v in x],"mean":float(pooled.mean()),"world_paired_mean_ci":ci(pooled),
           "nonlast_per_seed":[v["nonlast"] for v in x],"pair_both_per_seed":[v["pair_both"] for v in x],"target_pair_both_per_seed":[v["target_pair_both"] for v in x],
           "target_other_accuracy_per_seed":[v["target_unchanged_other_accuracy"] for v in x],"unknown_accuracy_per_seed":[v["unknown_accuracy"] for v in x],
           "zero_per_seed":[v["summary"]["zero"]["accuracy"] for v in r],"freeze_after1_per_seed":[v["summary"]["freeze_after1"]["accuracy"] for v in r],
           "swap_per_seed":[v["summary"].get("swap",{}).get("accuracy") for v in r],"B1_last_accuracy":r[0]["B1"]["B1_last"]["accuracy"],"worlds":len(pooled)}
    C=out["conditions"]
    mandatory={k:.98 for k in ("F01_clean","F01_gap4","F01_gap8")}
    mandatory.update({k:.9 for k in ("F02_2","F02_4","F03")})
    fails=[]
    for k,v in mandatory.items():
       if min(C[k]["accuracy_per_seed"]) < v: fails.append(f"{k} threshold {v}")
    for k in ("F02_2","F02_4"):
        if min(C[k]["nonlast_per_seed"])<.85:fails.append(k+" nonlast")
        if min(C[k]["pair_both_per_seed"])<.8:fails.append(k+" paired")
        if min(C[k]["target_pair_both_per_seed"])<.8:fails.append(k+" targeted paired")
        if not all(a>b and a>z for a,b,z in zip(C[k]["accuracy_per_seed"],C[k]["swap_per_seed"],C[k]["zero_per_seed"])): fails.append(k+" causal direction")
    if min(C["F03"]["pair_both_per_seed"])<.8:fails.append("F03 paired")
    out["G1"]={"result":"FAIL" if fails else "PASS","failing_conservative_seed_strata":fails,"note":"Per-seed minima, stricter than mean-only; pair global rotation and isolated target both shown."}
    gains=[]
    for s in cond:
        a0=cond[s]["F04_0"]["raw"];a32=cond[s]["F04_32"]["raw"]
        assert [w["world"] for w in a0]==[w["world"] for w in a32];assert [w["gold"] for w in a0]==[w["gold"] for w in a32]
        gains.append(np.array([conv(d32)-conv(d0) for d0,d32 in zip(a0,a32)]))
    delta=[float(x.mean()) for x in gains];mean_delta=np.array(gains).mean(0)
    out["G2"]={"result":"PASS" if not fails and min(delta)>=-.1 and C["F02_8OOD"]["mean"]>=.85 else "PARTIAL" if not fails and min(delta)>=-.1 else "FAIL","delta32_vs0_per_seed":delta,"mean_delta":float(mean_delta.mean()),"paired_world_ci":ci(mean_delta),
                 "controlled_extension_8entities_mean":C["F02_8OOD"]["mean"],"controlled_extension_note":"Conservative evaluator-only utility criterion 8entity accuracy ≥85%; if interpreted beyond spec, report separate result and avoid automatic full gate claim."}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print(json.dumps({"G1":out["G1"],"G2":out["G2"],"mean":{k:v["mean"] for k,v in C.items()}},indent=2))
if __name__=="__main__":main()
