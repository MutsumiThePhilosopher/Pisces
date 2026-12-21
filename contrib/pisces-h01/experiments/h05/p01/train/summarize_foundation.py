"""Aggregate DEVELOPMENT-only foundation results, no confirm reader."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/"results"/"foundation"
def main():
    rows=[];dev=[];curve=[]
    for path in sorted(P.iterdir()):
        if not (path/"exit.json").exists() or not (path/"progress.jsonl").exists():continue
        exit=json.loads((path/"exit.json").read_text())
        meta=json.loads((path/"manifest-000000.json").read_text())
        resume=json.loads((path/"resume.json").read_text())
        recs=[json.loads(s) for s in (path/"progress.jsonl").read_text().splitlines()]
        last=recs[-1]
        r={"run":path.name,"kind":meta["args"]["kind"],"seed":meta["args"]["seed"],
           "fixed128":meta["args"]["fixed128"],"steps":exit["reached_step"],
           "sampled_worlds":exit["sampled_worlds_this_run"],"nqueries":meta["args"]["nqueries"],
           "wall_s":exit["wall_s"],"cpu_s":exit["cpu_s"],"rss_peak_kib":exit["rss_peak_kib"],
           "state_bytes":meta["resources"]["state_bytes"],"query_scratch_bytes":meta["resources"]["query_scratch_bytes"],
           "params":meta["resources"]["params"],"weight_sha256":resume["model_sha256"],
           "last_grad_first_event":(last["history_gradient_by_position"] or [None])[0]}
        rows.append(r)
        for d in last["dev"]:
            dev.append({**r,**d["config"],"acc":d["primary"]["accuracy"],"nonlast":d["primary"]["nonlast_accuracy"],
                        "pair_both":d["counterfactual_both_correct"],"pair_changed":d["cf_outputs_changed"],
                        "zero":d["zero"]["accuracy"],"freeze":d["frozen_prefix1"]["accuracy"],
                        "read_disabled":d["read_disabled"]["accuracy"],"recency":d["recency_last_accuracy"],"brier":d["primary"]["brier"],"nll":d["primary"]["nll"]})
        for rec in recs:
            for d in rec["dev"]:
                curve.append({"run":path.name,"step":rec["step"],"wall_s":rec["wall_s"],"train_loss":rec["running_train_loss"],
                              "train_accuracy":rec["running_train_accuracy"],**d["config"],"dev_accuracy":d["primary"]["accuracy"],
                              "dev_pair_both":d["counterfactual_both_correct"]})
    for path,rr in ((P/"runs.csv",rows),(P/"dev_per_seed.csv",dev),(P/"curves.csv",curve)):
        if rr:
            with path.open("w") as f:
                w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
    s=["# P0.1 foundation: training and development, no blind confirmation here",
       "All runs report actual seeds, model hashes, data code lock, gradients, CPU/wall and peak RSS.",
       "Fixed128 rows are debug-overfit only; online rows sample disjoint training worlds. Dev worlds fixed across models.",
       "F04 different difficulty dev conditions use independent seed groups; compare distributions only. Formal paired condition and G1/G2 claims require independent evaluator.",
       "No model in this directory was selected using confirm results; no learned natural-language semantic test.",
       "","| run | steps | training worlds | state B | params | wall s | CPU s | peak RSS MiB |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:s.append(f"| {r['run']} | {r['steps']} | {r['sampled_worlds']} | {r['state_bytes']} | {r['params']} | {r['wall_s']:.2f} | {r['cpu_s']:.2f} | {r['rss_peak_kib']/1024:.1f} |")
    s+=["","| run | condition | acc | nonlast | pair both | zero | freeze | recency |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    fmt=lambda x: "-" if x is None else f"{100*x:.2f}%"
    for d in dev:
        s.append(f"| {d['run']} | {d['family']}-{d['entities']}/extra{d['distractors']} | "+" | ".join(fmt(d[k]) for k in ("acc","nonlast","pair_both","zero","freeze","recency"))+" |")
    (P/"DEV_SUMMARY.md").write_text("\n".join(s)+"\n")
    print(f"{len(rows)} finished runs included")
if __name__=="__main__":main()
