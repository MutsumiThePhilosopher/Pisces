#!/usr/bin/env python3
"""Aggregate triplet seeds, paired same-world controls, and honest screening outcome."""
import argparse
import collections
import csv
import json
from pathlib import Path
import statistics
import numpy as np

def fmt(x): return round(float(x)*100,3)
def mean(x): return statistics.mean(x)
def describe(v):
    v=list(v); m=mean(v)
    d={"seed_values":v,"mean":m}
    if len(v)>1:
        d["sample_std"]=statistics.stdev(v)
        if len(v)==3: # approximate across independent training seeds; low power
            delta=4.303*d["sample_std"]/len(v)**.5
            d["t95_interval"]=[m-delta,m+delta]
    return d

def main():
    ap=argparse.ArgumentParser();ap.add_argument("directory",type=Path);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    rec=[]
    for p in sorted(a.directory.glob("*.json")):
        if "smoke" in p.name:continue
        r=json.loads(p.read_text());r["_path"]=str(p);rec.append(r)
    lookup={(x["family"],x["kind"],x["seed"],e["split"],e["condition"]):e for x in rec for e in x["eval"]}
    seeds=collections.defaultdict(set)
    by=collections.defaultdict(dict)
    for (family,kind,seed,split,cond),v in lookup.items():
        by[(family,kind,split,cond)][seed]=v["accuracy"]
        seeds[family].add(seed)
    paired=[]
    controls={"cmm":[("ext","full"),("full","clear_state"),("full","swap_state"),("full","clear_ltm"),("full","swap_ltm"),("full","no_read"),("full","no_write")],
        "plastic":[("base","full"),("ext","full"),("full","clear_state"),("full","swap_state"),("full","clear_p"),("full","swap_p"),("full","off_query_p"),("full","off_every_step"),("full","multi_full")]}
    for family,tests in controls.items():
        splits=set(k[2] for k in by if k[0]==family)
        for split in sorted(splits):
            for kind,cond in tests:
                left=by[(family,"full",split,"full")];right=by.get((family,kind,split,cond),{})
                match=sorted(left.keys()&right.keys())
                if not match:continue
                diffs=[left[s]-right[s] for s in match]
                paired.append({"family":family,"split":split,"left":"full/full","right":kind+"/"+cond,"seeds":match,**describe(diffs)})
            if family=="plastic":
                left=by.get((family,"full",split,"multi_full"),{});right=by.get((family,"full",split,"freeze_p_multi"),{})
                match=sorted(left.keys()&right.keys())
                if match: paired.append({"family":family,"split":split,"left":"full/multi_full","right":"full/freeze_p_multi","seeds":match,**describe([left[s]-right[s] for s in match])})
    pairs_checked=0
    by_file={(x["family"],x["kind"],x["seed"]):x for x in rec}
    for (family,kind,seed),r in by_file.items():
        if "pairs_sha256" not in r:continue
        path=Path(r["_path"]).with_suffix(".pairs.npz")
        reference=Path(by_file[(family,"full",seed)]["_path"]).with_suffix(".pairs.npz")
        with np.load(path,allow_pickle=False) as z,np.load(reference,allow_pickle=False) as ref:
            for k in z.files:
                split=k.rsplit("/",1)[0]
                # Ensure exact same oracle/queries across hypotheses and architectures.
                assert np.array_equal(z[k][:,1:],ref[split+"/full"][:,1:]),(path,k)
                pairs_checked+=len(z[k])
    summary=[{"family":k[0],"kind":k[1],"split":k[2],"condition":k[3],
             "seeds":sorted(v),**describe([v[s] for s in sorted(v)])} for k,v in sorted(by.items())]
    resources=[]
    for (f,k), runs in __import__("itertools").groupby(sorted(rec,key=lambda x:(x["family"],x["kind"])),lambda x:(x["family"],x["kind"])):
        rs=list(runs)
        resources.append(dict(family=f,kind=k,parameters=rs[0]["model"]["parameters"],
            state_bytes=rs[0]["model"]["state_bytes_per_world"],
            train_seconds=describe([r["train"]["wall_seconds"] for r in rs]),
            total_seconds=describe([r["wall_seconds"] for r in rs]),
            peak_rss_kib_max=max(r["peak_rss_kib"] for r in rs),
            per_query_amortized_seconds=describe([sum(e["seconds"] for e in r["eval"] if e["condition"]=="full")/
              sum(e["n"] for e in r["eval"] if e["condition"]=="full") for r in rs])))
    screening={}
    for f in ("cmm","plastic"):
        def diff(split,right):
            return next((x for x in paired if x["family"]==f and x["split"]==split and x["left"]=="full/full" and x["right"]==right),None)
        def strong(x):
            return x is not None and len(x["seed_values"])==3 and x["mean"]>=.05 and sum(v>0 for v in x["seed_values"])>=2
        actual_splits=sorted({k[2] for k in by if k[0]==f})
        passes=[]
        for split in actual_splits:
            c=diff(split,"full/clear_state");s=diff(split,"full/swap_state")
            full=by[(f,"full",split,"full")]
            if full and mean(full.values())>.25 and strong(c) and strong(s):
                passes.append(split)
        direct=["full/clear_ltm","full/no_read"] if f=="cmm" else ["full/clear_p","full/swap_p","full/off_query_p"]
        witness=[]
        for split in actual_splits:
            if "ood" in split and strong(diff(split,"ext/full")) and any(strong(diff(split,x)) for x in direct):
                if all((diff(other,"ext/full") or {"mean":-1})["mean"]>=-.05 for other in actual_splits):
                    witness.append(split)
        screening[f]={"history_mechanism_pass_splits":passes,"complex_candidate_witness":witness,
            "decision":"CANDIDATE" if witness else "NOT RECOMMENDED at this budget/task"}
    out={"runs":len(rec),"raw_pairs_rows_audited":pairs_checked,"summary":summary,"paired_differences":paired,
         "resources":resources,"screening":screening}
    a.out.write_text(json.dumps(out,indent=2))
    path=a.out.with_suffix(".csv")
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summary[0]))
        writer.writeheader();writer.writerows(summary)
    print(json.dumps({"runs":len(rec),"raw_pairs_rows_audited":pairs_checked,"screening":screening,"resources":resources},indent=2))
if __name__=="__main__":main()
