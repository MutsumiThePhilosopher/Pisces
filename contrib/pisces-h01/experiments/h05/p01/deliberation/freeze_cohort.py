from pathlib import Path
import json,hashlib,sys
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
fam=sys.argv[1]
assert fam in ("shallow","ff","idle")
origin=json.loads((ROOT/"prereg/g35_recurrent_freeze.json").read_text())
reg={**origin,"stage":f"G35 first 1KiB cohort {fam} candidate frozen before confirm","family":fam,"k":8 if fam=="ff" else 0,"candidates":[]}
if fam=="idle":reg.update({"idle_ticks":4,"idle_elapsed":16})
for s in (11,23,47):
    p=ROOT/f"results/deliberation-{fam}-2k-s{s}"
    m=json.loads((p/"manifest.json").read_text())
    assert m["training_steps"]==2000 and m["args"]["seed"]==s
    assert sha(p/"weights.npz")==m["weights_sha256"]
    d=next(x for x in origin["candidates"] if x["seed"]==s)
    assert d["source_sha256"]==m["source_sha256"]
    reg["candidates"].append({"seed":s,"path":str((p/"weights.npz").relative_to(ROOT)),
        "sha256":m["weights_sha256"],"manifest_sha256":sha(p/"manifest.json"),"develop_sha256":sha(p/"develop.json"),
        "foundation_sha256":d["foundation_sha256"],"gate_evidence_sha256":d["gate_evidence_sha256"],
        "source_sha256":m["source_sha256"],"train_steps":m["training_steps"],"world_draws_per_config":m["world_draws_per_config"],
        "train_wall_s":m["train_wall_s"],"train_cpu_s":m["train_cpu_s"]})
out=ROOT/f"prereg/g35_{fam}_freeze.json"
assert not out.exists()
out.write_text(json.dumps(reg,indent=2)+"\n")
print(out,sha(out))
