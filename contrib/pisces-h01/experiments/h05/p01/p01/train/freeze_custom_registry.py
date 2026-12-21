"""Freeze exact completed 2k custom candidate set before independent evaluator."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(".").resolve()
BASE=ROOT/"p01/results/custom_adaptation"
A=ROOT/"p01/prereg/CUSTOM_G7_FROZEN.json"
SEEDS=(617,641,689)
files=[
 "p01/models/custom_fast.py","models/core.py","p01/models/upstream_interventions.py","p01_schema.py",
 "p01/env/plastic_support.py","p01/train/fast_adaptation.py","p01/eval/custom_g7_report.py",
 "p01/prereg/CUSTOM_FAST_PROTOCOL.md",
]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[]; paired={}
for seed in SEEDS:
    for kind in ("fast","gru_bytes"):
        dr=BASE/f"final_{kind}_{seed}"
        info=json.loads((dr/"training.json").read_text())
        assert info["steps"]==info["requested_steps"]==2000
        assert info["world_samples"]==64000 and info["state_bytes_per_world"]==1024
        assert info["kind"]==kind and info["seed"]==seed
        assert sha(dr/"weights.npz")==info["weights_sha256"]
        assert info["stop_reason"]=="requested_steps_complete"
        paired.setdefault(seed,set()).add(info["world_draw_hash"])
        rel=dr.relative_to(ROOT)
        evaldir=BASE/f"blind_{kind}_{seed}"
        rows.append({"kind":kind,"seed":seed,"steps":2000,"batch":32,
                     "world_samples":info["world_samples"],"unique_world_hashes":info["unique_world_hashes"],
                     "world_draw_hash":info["world_draw_hash"],"state_bytes":info["state_bytes_per_world"],
                     "parameters":info["parameters"],"config":info["config"],
                     "weights_path":str(rel/"weights.npz"),"weights_sha256":sha(dr/"weights.npz"),
                     "training_manifest":str(rel/"training.json"),"manifest_sha256":sha(dr/"training.json"),
                     "evaluation_out":str(evaldir.relative_to(ROOT)),
                     "blind_argv":["python","-m","p01.train.fast_adaptation","evaluate","--kind",kind,
                        "--checkpoint",str(rel),"--out",str(evaldir.relative_to(ROOT)),"--worlds","512","--batch","32",
                        "--threads","1","--max-wall","150","--max-cpu","150","--blind"]})
assert all(len(x)==1 for x in paired.values()),paired
ledger=[json.loads(x) for x in (ROOT/"results/resource_ledger.jsonl").read_text().splitlines()]
start=next(x for x in ledger if x.get("kind")=="start" and x.get("name")=="custom_f07_3seed")
finish=next(x for x in ledger if x.get("kind")=="finish" and x.get("run_id")==start["run_id"])
assert finish["exit_code"]==0 and all((ROOT/f).stat().st_mtime<=start["ts"] for f in files)
out={"protocol":"G7-custom-delta-v1","scope":"fixed 2k custom candidate vs equal-byte recurrent comparator; official upstream NOT_RUN",
     "confirmation_seed_commitment":"4d6a3fbe9d2499005cf40a6d6d0a5ba2bd4d471fc2c0e70f879f3d37084eee7a",
     "seed_record":"reviewer-held integer, SHA256(str(seed)); pass via stdin only; exact same evaluator seed all rows",
     "source_sha256":{f:sha(ROOT/f) for f in files},"source_mtime_precedes_cohort_start":True,
     "budget_start":start,"budget_finish":finish,"candidates":rows,
     "dependencies":{"torch":"2.9.1+cpu","numpy":"2.3.5","python":"3.12.16"},
     "notes":"Blind reviewer must use budget supervisor within assigned lease (PYTHONPATH=/tmp/p01-deps:$PWD), never send seed to trainer. Custom P sole state; direct P intervention equivalences acknowledged. PS and official G6/G7 NOT_RUN/evidence limited."}
A.write_text(json.dumps(out,indent=2))
print("frozen",len(rows),"registry_sha256",sha(A))
