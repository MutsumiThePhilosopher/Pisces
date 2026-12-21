"""Paired world-level analysis for custom adaptation; accepts locked eval dirs."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
PAIR_KEYS=("queries","y_before","y_after","y_donor","strata","query_seeds","hashes")

def get_meta(path):
    d=json.loads((path/"evaluation.json").read_text())
    return d

def load_cases(path):
    meta=get_meta(path)
    out={}
    for c in meta["case_results"]:
        if c["status"]!="COMPLETE":raise ValueError(f"not complete:{c}")
        f=path/c["raw_file"]
        if hashlib.sha256(f.read_bytes()).hexdigest()!=c["raw_sha256"]:raise ValueError("raw hash")
        with np.load(f,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        out[(c["split"],c["mode"],c["distractors"])]=arrays
    return meta,out

def world_acc(arr,condition,stratum,*,label="y_after"):
    mask=arr["strata"]==stratum
    if not np.all(mask.sum(axis=1)>0):raise ValueError("stratum empty")
    return ((arr["pred/"+condition]==arr[label])*mask).sum(axis=1)/mask.sum(axis=1)

def paired_ci(seed_vectors,nboots=2000):
    r=np.random.default_rng(0x6701)
    v=[np.asarray(d,dtype=float) for d in seed_vectors]
    per=[float(x.mean()) for x in v]
    boots=[]
    for _ in range(nboots):
        group=r.integers(len(v),size=len(v))
        boots.append(float(np.mean([v[i][r.integers(len(v[i]),size=len(v[i]))].mean() for i in group])))
    return {"seed_means":per,"mean":float(np.mean(per)),"bootstrap_95":np.quantile(boots,[.025,.975]).tolist(),"worlds_per_seed":[len(x) for x in v]}

def report(fastpaths,grupaths):
    fs={};gs={}
    for p in fastpaths:
        m,r=load_cases(p);assert m["kind"]=="fast";fs[m["train_seed"]]=(m,r)
    for p in grupaths:
        m,r=load_cases(p);assert m["kind"]=="gru_bytes";gs[m["train_seed"]]=(m,r)
    seeds=sorted(fs)
    if set(seeds)!=set(gs):raise ValueError("training seed mismatch")
    for pairs in (fs,gs):
        if len({m["seed_commitment"] for m,_ in pairs.values()})!=1:raise ValueError("inconsistent evaluator seed")
        if len({m["scope"] for m,_ in pairs.values()})!=1:raise ValueError("mixed evaluation scope")
    if fs[seeds[0]][0]["scope"]!=gs[seeds[0]][0]["scope"]:raise ValueError("mixed candidate scopes")
    allcases=set(fs[seeds[0]][1])
    rows=[];primary=None
    for c in sorted(allcases):
        split,mode,d=c
        strata=["new_seen","new_unseen"] if mode=="affine" else ["new_seen"]
        for st in strata:
            v={"gain_vs_gru":[],"direct_P_off_loss":[],"actual_support_gain":[],"old_retention":[],"donor_direction":[],"swap_target_loss":[],"native":[],"gru":[],"old_before":[],"old_after":[]}
            for s in seeds:
                fm,f=fs[s];gm,g=gs[s];x=f[c];y=g[c]
                if fm["seed_commitment"]!=gm["seed_commitment"]:raise ValueError("seed commitment mismatch")
                for k in PAIR_KEYS:
                    if not np.array_equal(x[k],y[k]):raise ValueError("pair mismatch "+str((s,c,k)))
                native=world_acc(x,"native",st)
                gru=world_acc(y,"native",st)
                before=world_acc(x,"before",st)
                old_before=world_acc(x,"before","old")
                old_after=world_acc(x,"native","old")
                off=world_acc(x,"query_P_off",st)
                donor_swap=world_acc(x,"query_P_swap",st,label="y_donor")
                donor_native=world_acc(x,"native",st,label="y_donor")
                swap_target=world_acc(x,"query_P_swap",st)
                if not np.all(x["y_after"][x["strata"]==st]!=x["y_donor"][x["strata"]==st]):raise ValueError("donor answers not all different")
                for k,z in {
                    "gain_vs_gru":native-gru,"direct_P_off_loss":native-off,"actual_support_gain":native-before,
                    "old_retention":old_after-old_before,"donor_direction":donor_swap-donor_native,"swap_target_loss":native-swap_target,
                    "native":native,"gru":gru,"old_before":old_before,"old_after":old_after,
                }.items():v[k].append(z)
            result={k:paired_ci(z) for k,z in v.items()}
            item={"case":c,"stratum":st,"metrics":result}
            rows.append(item)
            if c==("confirm_iid","association",8) and st=="new_seen":primary=item
    scope=next(iter(fs.values()))[0]["scope"]
    gate="NOT_RUN"
    if primary and scope=="blind independent evaluator":
        m=primary["metrics"]
        complete=len(seeds)>=3 and min(m["native"]["worlds_per_seed"])>=512
        def good(z):
            return z["mean"]>=.05-1e-9 and min(z["seed_means"])>0 and z["bootstrap_95"][0]>0
        relative=all(good(m[k]) for k in ("gain_vs_gru","direct_P_off_loss","actual_support_gain","donor_direction"))
        retention=min(m["old_retention"]["seed_means"])>=-.05-1e-9
        reliable=all(m[k]["mean"]>=.80-1e-9 for k in ("native","old_before","old_after"))
        gate="CUSTOM_SCREEN_PASS" if complete and relative and m["swap_target_loss"]["mean"]>0 and retention and reliable else "CUSTOM_PARTIAL_OR_FAIL"
    return {"scope":scope,"train_seeds":seeds,"cases":rows,"screen":gate,
            "strict_PS_06_08_09":"NOT_RUN","official_CMM_Plastic_CTM":"NOT_RUN",
            "caution":"custom P matrix is sole state; clear/off and swap state equivalents. Separate resource dimensions. No alpha claim."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fast",type=Path,action="append",required=True)
    p.add_argument("--gru",type=Path,action="append",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();r=report(a.fast,a.gru);a.out.write_text(json.dumps(r,indent=2));print(r["screen"],r["scope"])
if __name__=="__main__":main()
