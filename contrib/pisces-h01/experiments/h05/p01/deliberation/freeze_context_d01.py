"""Freeze exact six context D01 repair candidates before independent confirmation."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    t=p.read_text()
    return json.loads(t[:-2] if t.endswith(chr(92)+"n") else t)
registry={"stage":"D01 state-conditioned-write repair frozen after in-family development, before independent confirmation",
          "protocol_sha256":sha(ROOT/"prereg/context_write_development.md"),"state_bytes":1024,
          "query_k":0,"query_elapsed":0,"variants":{},"blind_seed_commitment":(ROOT/"prereg/blind_seed_d01_repair.sha256").read_text().strip()}
allm=[]
for mode in ('state','x_control'):
    cc=[]
    for seed in (11,23,47):
        p=ROOT/f"results/context-d01-original-{mode}-2k-s{seed}"
        m=load(p/"manifest.json")
        assert m["actual_steps"]==2000 and m["args"]["seed"]==seed and m["args"]["mode"]==mode and m["args"]["address"]=="original"
        assert sha(p/"weights.npz")==m["weights_sha256"]
        assert load(p/"manifest.json")==load(p/"normalized_json/manifest.json")
        old=ROOT/m["args"]["foundation"];assert sha(old)==m["foundation_sha256"]
        gate=ROOT/m["args"]["gate_evidence"];g=json.loads(gate.read_text());assert g["G1"]==g["G2"]=="PASS" and g["foundation_sha256"]==m["foundation_sha256"]
        for f,h in m["source_sha256"].items():assert sha(ROOT/f)==h
        cc.append({"seed":seed,"path":str((p/"weights.npz").relative_to(ROOT)),"sha256":m["weights_sha256"],
                   "raw_manifest_sha256":sha(p/"manifest.json"),"normalized_manifest_sha256":sha(p/"normalized_json/manifest.json"),
                   "raw_develop_sha256":sha(p/"develop.json"),"normalized_develop_sha256":sha(p/"normalized_json/develop.json"),
                   "raw_context_ablation_sha256":sha(p/"context_ablation.json"),
                   "normalization_audit_sha256":sha(p/"normalized_json/normalization_audit.json"),
                   "foundation_sha256":m["foundation_sha256"],"foundation_gate_sha256":sha(gate),
                   "source_sha256":m["source_sha256"],"train_steps":m["actual_steps"],"data_digest":m["data_digest"],
                   "resources":m["context_resources"],"world_draws_per_family":m["world_draws_per_family"]})
        allm.append(m)
    registry["variants"][mode]={"kind":"deliberation_context","family":"context_"+mode,"candidates":cc}
ref=allm[0]
for m in allm:
    assert m["source_sha256"]==ref["source_sha256"] and m["data_digest"]==ref["data_digest"] and m["world_draws_per_family"]==ref["world_draws_per_family"]
    for k in ('context_parameters','extra_dense_value_candidate_read_macs','extra_value_candidate_linear_macs','extra_persistent_bytes'):
        assert m["context_resources"][k]==ref["context_resources"][k]
p=ROOT/"prereg/d01_context_repair_freeze.json";assert not p.exists();p.write_text(json.dumps(registry,indent=2)+chr(10))
print(p,sha(p))
