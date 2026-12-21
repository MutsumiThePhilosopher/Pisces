"""Freeze corrected candidate and same-world original/control for new independent seed.
No secret read: only commitment file passed by reviewer. Run after parent approves."""
import hashlib,json
from pathlib import Path
ROOT=Path(".")
SEEDS=(617,641,689)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    dest=Path("p01/prereg/CONTEXT_FAST_FROZEN.json")
    if dest.exists():raise ValueError("registry already locked")
    commit=Path("prereg/blind_seed_custom_g7_repair.sha256").read_text().split()[0]
    if len(commit)!=64:raise ValueError("commitment")
    old=Path("p01/prereg/CUSTOM_G7_FROZEN.json")
    if sha(old)!="baed0f208e880efde742dc8d463894e15f11dd0083ff6b710a32e056530a2882":raise ValueError("old registry changed")
    lockfiles=[Path("p01/prereg/CONTEXT_FAST_SOURCE_LOCK.sha256"),Path("p01/prereg/CONTEXT_FAST_RUNNER_LOCK.sha256")]
    files={}
    for lock in lockfiles:
        files[str(lock)]=sha(lock)
        for line in lock.read_text().splitlines():
            h,n=line.split(maxsplit=1)
            n=n.strip();p=Path(n)
            if sha(p)!=h:raise ValueError(f"preregistered source changed {n}")
            files[n]=h
    for n in ("p01/prereg/CUSTOM_G7_FROZEN.json","p01/models/custom_fast.py","p01/train/fast_adaptation.py","models/core.py","p01_schema.py","p01_data.py","p01/env/plastic_support.py","p01/models/upstream_interventions.py","p01/eval/custom_g7_report.py","p01/eval/report_context_correction.py","p01/train/freeze_context_registry.py"):
        files[n]=sha(Path(n))
    entries=[]
    hashes={}
    for seed in SEEDS:
        for label,kind,base,mod in (
            ("corrected","fast","p01/results/context_correction/fast_","p01.eval.confirm_context_fast"),
            ("original","fast","p01/results/custom_adaptation/final_fast_","p01.train.fast_adaptation"),
            ("gru","gru_bytes","p01/results/custom_adaptation/final_gru_bytes_","p01.train.fast_adaptation")):
            c=Path(base+str(seed));w=c/"weights.npz";mf=c/"training.json"
            m=json.loads(mf.read_text())
            assert m["seed"]==seed and m["steps"]==2000 and m["state_bytes_per_world"]==1024 and m["stop_reason"]=="requested_steps_complete"
            assert sha(w)==m["weights_sha256"]
            if kind=="fast":assert m["parameters"]==15935
            if label=="corrected":assert m["variant"]=="context-factorized-dense-product-v1"
            h=m["world_draw_hash"]
            if seed in hashes:assert hashes[seed]==h
            else:hashes[seed]=h
            output=f"p01/results/context_correction/independent_{label}_{seed}"
            argv=["python","-m",mod,"evaluate","--kind",kind,"--checkpoint",str(c),"--out",output,"--worlds","512","--batch","32","--threads","1","--max-wall","240","--max-cpu","240","--blind"]
            entries.append(dict(label=label,seed=seed,checkpoint=str(c),weights_sha256=sha(w),training_sha256=sha(mf),world_draw_hash=h,argv=argv,seed_via_stdin=True))
    obj={"protocol":"G7-context-correction-independent-v1","scope":"custom only, fresh independent confirmation; official G6/G7 upstream NOT_RUN","commitment_sha256":commit,"old_registry_sha256":sha(old),"files":files,"entries":entries,"thresholds":{"old_retention_delta_min_each_seed":-.05,"old_new_accuracy_mean_min":.8,"old_after_improvement_min_mean_vs_original":.05,"same_direction_each_seed":True,"new_seen_loss_max_each_seed_vs_original":.05,"min_gain_vs_equal_bytes_gru_and_P_off":.05,"paired_ci_low_gt_zero":True,"direct_P_swap_follow_donor":True},"notes":"All nine checkpoints independently evaluated with same fresh reviewer seed. Do not compare numerically across previous confirmation seed; old checkpoints re-evaluated. No tuning based on results."}
    dest.write_text(json.dumps(obj,indent=2))
    print(dest,sha(dest))
if __name__=="__main__":main()
