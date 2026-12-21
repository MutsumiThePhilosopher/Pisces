"""Fresh same-world context correction vs old fast and same-byte GRU."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from summarize_g12 import ci
ROOT=Path(__file__).resolve().parents[1]
def read(c):
 out=ROOT/c["argv"][c["argv"].index("--out")+1];meta=json.load(open(out/"evaluation.json"));rows={}
 for r in meta["case_results"]:
    assert r["status"]=="COMPLETE" and r["n"]==512
    p=out/r["raw_file"];assert hashlib.sha256(p.read_bytes()).hexdigest()==r["raw_sha256"]
    with np.load(p,allow_pickle=False) as z:rows[(r["split"],r["mode"],r["distractors"])]={k:z[k] for k in z.files}
 return meta,rows
def scores(x,pred,stratum,gold="y_after"):
 mask=x["strata"]==stratum;assert np.all(mask.sum(1)>0)
 return ((x["pred/"+pred]==x[gold])*mask).sum(1)/mask.sum(1)
def metric(v):
 v=np.array(v);m=v.mean(0);return {"per_seed":v.mean(1).tolist(),"mean":float(m.mean()),"world_paired_ci":ci(m)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--registry",required=True);p.add_argument("--out",required=True);a=p.parse_args();r=json.load(open(a.registry))
 d={(c["label"],c["seed"]):read(c) for c in r["entries"]};seeds=(617,641,689);ref=d["corrected",617][1];out={"n":512,"seeds":seeds,"scope":"new blind custom repair not official upstream","cases":{}}
 for case in ref:
    for st in (("new_seen","new_unseen") if case[1]=="affine" else ("new_seen",)):
        v={}
        for s in seeds:
            x=d["corrected",s][1][case];g=d["gru",s][1][case];old=d["original",s][1][case]
            for k in ("queries","y_before","y_after","y_donor","strata","query_seeds","hashes"):
                assert all(np.array_equal(x[k],other[k]) for other in (g,old,ref[case]))
            native=scores(x,"native",st);gru=scores(g,"native",st);orig=scores(old,"native",st)
            old_before=scores(x,"before","old");old_after=scores(x,"native","old")
            old_orig_before=scores(old,"before","old");old_orig_after=scores(old,"native","old")
            delta={"corrected":native,"original":orig,"gru":gru,"old_before":old_before,"old_after":old_after,
                "native_minus_gru":native-gru,"native_minus_original":native-orig,
                "P_off_deficit":native-scores(x,"query_P_off",st),"support_gain":native-scores(x,"before",st),
                "retention_delta":old_after-old_before,"original_retention_delta":old_orig_after-old_orig_before,
                "retention_improvement":(old_after-old_before)-(old_orig_after-old_orig_before),
                "donor_direction":scores(x,"query_P_swap",st,"y_donor")-scores(x,"native",st,"y_donor"),
                "swap_target_loss":native-scores(x,"query_P_swap",st),"frozen_support_loss":native-scores(x,"support_frozen",st)}
            for k,z in delta.items():v.setdefault(k,[]).append(z)
        out["cases"][f"{case}:{st}"]={k:metric(x) for k,x in v.items()}
 primary=out["cases"]["('confirm_iid', 'association', 8):new_seen"]
 def ok(k):return primary[k]["mean"]>=.05 and min(primary[k]["per_seed"])>0 and primary[k]["world_paired_ci"][0]>0
 out["custom_G7"]="PASS" if all(ok(k) for k in ("native_minus_gru","P_off_deficit","support_gain","donor_direction")) and min(primary["retention_delta"]["per_seed"])>=-.05 and primary["swap_target_loss"]["mean"]>0 and all(primary[k]["mean"]>=.80 for k in ("corrected","old_before","old_after")) else "FAIL"
 out["official_CMM_Plastic_CTM"]="NOT_RUN"
 Path(a.out).write_text(json.dumps(out,indent=2));print(json.dumps({"custom_G7":out["custom_G7"],"primary":primary},indent=2))
if __name__=="__main__":main()
