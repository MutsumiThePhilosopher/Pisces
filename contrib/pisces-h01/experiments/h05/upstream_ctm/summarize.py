"""Summarize full per-seed results; all seeds retained, no cherry-picking."""
import argparse
from pathlib import Path
import json, statistics

def dist(xs):
    return {"values":xs,"mean":statistics.mean(xs),"sample_sd":statistics.stdev(xs) if len(xs)>1 else None}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);args=p.parse_args()
    rs=[json.loads(x.read_text()) for x in sorted(args.directory.glob("*.json")) if not x.name.startswith("aggregate")]
    groups={}
    for r in rs: groups.setdefault(f'{r["model"]}:{r["width"]}',[]).append(r)
    out={}
    for k,rows in groups.items():
        rows.sort(key=lambda r:r["seed"])
        s={"seeds":[r["seed"] for r in rows],"parameters":rows[0]["parameters"],"train_sec":dist([r["training_sec"] for r in rows]),"peak_rss_kib":dist([r["peak_rss_kib_linux"] for r in rows]),"latency_sec_batch":dist([r["compute"]["wall_sec_per_batch"] for r in rows]),"profile_counted_flops_batch":dist([r["compute"]["profile_counted_flops_per_batch"] for r in rows])}
        for split in ("validation","unseen_sequence_test","extreme_ood"):
            v={}
            for metric in ("accuracy_per_tick","exact_sequence_per_tick","tail_half_per_tick","final_position_accuracy"):
                obs=[r[split][metric] for r in rows]
                v[metric]=[dist(list(t)) for t in zip(*obs)]
            if rows[0]["model"]=="ctm":
                for control in ("intervention_freeze","intervention_swap"):
                    obs=[r[split][control]["accuracy_per_tick"] for r in rows]
                    v[control+"_accuracy_by_tick"]=[dist(list(t)) for t in zip(*obs)]
                v["tail_final_minus_first"]=dist([r[split]["tail_half_per_tick"][-1]-r[split]["tail_half_per_tick"][0] for r in rows])
                v["all_final_minus_first"]=dist([r[split]["accuracy_per_tick"][-1]-r[split]["accuracy_per_tick"][0] for r in rows])
            s[split]=v
        out[k]=s
    (args.directory/"aggregate.json").write_text(json.dumps(out,indent=2)+"\n")
    for key,s in out.items():
        print(key,"seeds",s["seeds"],"params",s["parameters"])
        for split in ("unseen_sequence_test","extreme_ood"):
            print(split,"last accuracy",s[split]["accuracy_per_tick"][-1],
                  "tail",s[split]["tail_half_per_tick"][-1],"exact",s[split]["exact_sequence_per_tick"][-1])
            if key.startswith("ctm"):
                print("tail gain",s[split]["tail_final_minus_first"],"overall gain",s[split]["all_final_minus_first"])
