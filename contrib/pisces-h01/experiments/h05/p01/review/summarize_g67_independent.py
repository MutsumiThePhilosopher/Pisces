"""Independent G7 summary: common-world paired bootstrap; fixed candidate cohorts."""
import json,hashlib
from pathlib import Path
import numpy as np
from summarize_g12 import ci
ROOT=Path(__file__).resolve().parents[1]
def read(c):
    out=ROOT/c["evaluation_out"];meta=json.load(open(out/"evaluation.json"));rows={}
    for r in meta["case_results"]:
        assert r["status"]=="COMPLETE" and r["n"]==512
        p=out/r["raw_file"];assert hashlib.sha256(p.read_bytes()).hexdigest()==r["raw_sha256"]
        with np.load(p,allow_pickle=False) as z:rows[(r["split"],r["mode"],r["distractors"])]={k:z[k] for k in z.files}
    return meta,rows
def scores(x,pred,stratum,gold="y_after"):
    mask=x["strata"]==stratum;assert np.all(mask.sum(1)>0)
    return ((x["pred/"+pred]==x[gold])*mask).sum(1)/mask.sum(1)
def metric(v):
    v=np.array(v);m=v.mean(0)
    return {"per_seed":v.mean(1).tolist(),"mean":float(m.mean()),"world_paired_ci":ci(m)}
def main():
    r=json.load(open(ROOT/"p01/prereg/CUSTOM_G7_FROZEN.json"));d={(c["kind"],c["seed"]):read(c) for c in r["candidates"]}
    seeds=sorted({s for _,s in d});ref=d["fast",seeds[0]][1];out={"seed_commitment":r["confirmation_seed_commitment"],"n":512,"seeds":seeds,"cases":{}}
    for case in ref:
        for st in (("new_seen","new_unseen") if case[1]=="affine" else ("new_seen",)):
            v={}
            for s in seeds:
                f=d["fast",s][1][case];g=d["gru_bytes",s][1][case]
                for k in ("queries","y_before","y_after","y_donor","strata","query_seeds","hashes"):
                    assert np.array_equal(f[k],g[k]) and np.array_equal(f[k],ref[case][k])
                native=scores(f,"native",st);gru=scores(g,"native",st);old_before=scores(f,"before","old");old_after=scores(f,"native","old")
                delta={"native":native,"gru":gru,"old_before":old_before,"old_after":old_after,"native_minus_gru":native-gru,
                    "P_off_deficit":native-scores(f,"query_P_off",st),"support_gain":native-scores(f,"before",st),
                    "retention_delta":old_after-old_before,"donor_direction":scores(f,"query_P_swap",st,"y_donor")-scores(f,"native",st,"y_donor"),
                    "swap_target_loss":native-scores(f,"query_P_swap",st),"frozen_support_loss":native-scores(f,"support_frozen",st)}
                for k,x in delta.items():v.setdefault(k,[]).append(x)
            out["cases"][f"{case}:{st}"]={k:metric(x) for k,x in v.items()}
    primary=out["cases"]["('confirm_iid', 'association', 8):new_seen"]
    def ok(k):return primary[k]["mean"]>=.05 and min(primary[k]["per_seed"])>0 and primary[k]["world_paired_ci"][0]>0
    # Spec retention > -5pp, fixed conservative screen per seed; raw task-specific
    # probe may demonstrate mechanism but cannot imply official CMM/Plastic CTM.
    out["custom_G7"]="PASS" if all(ok(k) for k in ("native_minus_gru","P_off_deficit","support_gain","donor_direction")) and min(primary["retention_delta"]["per_seed"])>=-.05 and primary["swap_target_loss"]["mean"]>0 else "FAIL"
    out["official_CMM_Plastic_CTM"]="NOT_RUN";out["G7_scope"]="custom delta P equal-state only; source upstream not executed"
    (ROOT/"results/G67_INDEPENDENT.json").write_text(json.dumps(out,indent=2))
    print(json.dumps({"custom_G7":out["custom_G7"],"primary":primary},indent=2))
if __name__=="__main__":main()
