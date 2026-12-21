"""Development-only paired summary; exact paths, never reads blind outputs."""
import json
from pathlib import Path
import statistics as stats
ROOT=Path("p01/results")
SEEDS=(617,641,689)
def mload(p):
    x=json.loads((p/"training.json").read_text())
    if x["steps"]!=2000 or x["requested_steps"]!=2000 or x["stop_reason"]!="requested_steps_complete":raise ValueError("incomplete")
    return x
def metrics(m):
    v=m["development_curve"][-1]["development"]
    a=v["association"];f=v["affine"]
    old0=a["old_before_vs_after_gold"]
    return dict(old_before=old0,old_after=a["old"],old_change=a["old"]-old0,new_seen=a["new_seen"],affine_new_seen=f["new_seen"],affine_new_unseen=f["new_unseen"])
def main():
    rows=[]
    for seed in SEEDS:
        ref=mload(ROOT/"custom_adaptation"/f"final_fast_{seed}")
        new=mload(ROOT/"context_correction"/f"fast_{seed}")
        gru=mload(ROOT/"custom_adaptation"/f"final_gru_bytes_{seed}")
        assert ref["world_draw_hash"]==new["world_draw_hash"]==gru["world_draw_hash"]
        assert ref["parameters"]==new["parameters"]==15935
        assert ref["state_bytes_per_world"]==new["state_bytes_per_world"]==gru["state_bytes_per_world"]==1024
        row={"seed":seed,"world_draw_hash":ref["world_draw_hash"],"original":metrics(ref),"corrected":metrics(new),"gru":metrics(gru),"process_cpu_seconds":{"original":ref["process_cpu_seconds"],"corrected":new["process_cpu_seconds"],"gru":gru["process_cpu_seconds"]},"peak_rss_kib":{"original":ref["peak_rss_kib"],"corrected":new["peak_rss_kib"],"gru":gru["peak_rss_kib"]}}
        rows.append(row)
    means={k:{f:stats.mean(r[k][f] for r in rows) for f in rows[0][k]} for k in ("original","corrected","gru")}
    gain=[r["corrected"]["old_after"]-r["original"]["old_after"] for r in rows]
    gates={"old_after_gain_mean_5pp_and_same_direction":stats.mean(gain)>=.05 and all(x>0 for x in gain),
           "old_after_mean_80pc":means["corrected"]["old_after"]>=.8,
           "new_seen_mean_80pc":means["corrected"]["new_seen"]>=.8,
           "old_retention_each_seed_5pp":all(r["corrected"]["old_change"]>=-.05 for r in rows),
           "new_seen_loss_each_seed_max5pp":all(r["corrected"]["new_seen"]-r["original"]["new_seen"]>=-.05 for r in rows)}
    out={"scope":"fixed development only","rows":rows,"means":means,"predeclared_dev_gates":gates,"all_dev_gates":all(gates.values())}
    (ROOT/"context_correction"/"DEV_SUMMARY.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
