"""Freeze exact 6 role+context composite 4k candidates before independent mixed/D01 confirm."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
registry={"stage":"composite role/context 4k independent D01 and mixed retention confirmation",
          "protocol_sha256":sha(ROOT/"prereg/context_role_composite_development.md"),"state_bytes":1024,
          "query_k":0,"query_elapsed":0,"variants":{},"blind_seed_commitment":(ROOT/"prereg/blind_seed_composite_d01.sha256").read_text().strip()}
allm=[]
for mode in ('state','x_control'):
 cc=[]
 for seed in (11,23,47):
  p=ROOT/f"results/context-composite-role-{mode}-4k-s{seed}"
  m=json.loads((p/"manifest.json").read_text())
  assert m["actual_steps"]==4000 and m["args"]["seed"]==seed and m["args"]["mode"]==mode and m["args"]["address"]=="role"
  assert sha(p/"weights.npz")==m["weights_sha256"]
  old=ROOT/m["args"]["foundation"];assert sha(old)==m["foundation_sha256"]
  gate=ROOT/m["args"]["gate_evidence"];g=json.loads(gate.read_text());assert g["G1"]==g["G2"]=="PASS" and g["foundation_sha256"]==m["foundation_sha256"]
  for f,h in m["source_sha256"].items():assert sha(ROOT/f)==h
  cps=[]
  for step in (1000,2000,3000,4000):
   q=p/f"checkpoint-step{step}";j=json.loads((q/"latest.json").read_text())
   assert j["completed_step"]==step and sha(q/"latest.weights.npz")==j["weights_sha256"] and sha(q/"latest.optim.npz")==j["optimizer_sha256"]
   cps.append({"step":step,"weights_sha256":j["weights_sha256"],"optimizer_sha256":j["optimizer_sha256"],
               "D01_probe_sha256":sha(q/"dev_D01_causal.json"),"mixed_probe_sha256":sha(q/"dev_mixed_retention.json")})
  cc.append({"seed":seed,"path":str((p/"weights.npz").relative_to(ROOT)),"sha256":m["weights_sha256"],
             "manifest_sha256":sha(p/"manifest.json"),"develop_sha256":sha(p/"develop.json"),
             "context_ablation_sha256":sha(p/"context_ablation.json"),"retention_sha256":sha(p/"retention_K0.json"),
             "progress_sha256":sha(p/"progress.jsonl"),"foundation_sha256":m["foundation_sha256"],
             "foundation_gate_sha256":sha(gate),"source_sha256":m["source_sha256"],"train_steps":m["actual_steps"],
             "data_digest":m["data_digest"],"resources":m["context_resources"],"world_draws_per_family":m["world_draws_per_family"],"milestones":cps})
  allm.append(m)
 registry["variants"][mode]={"kind":"deliberation_context","family":"role_context_"+mode,"candidates":cc}
ref=allm[0]
for m in allm:
 assert m["source_sha256"]==ref["source_sha256"] and m["data_digest"]==ref["data_digest"] and m["world_draws_per_family"]==ref["world_draws_per_family"]
 for k in ('context_parameters','extra_dense_value_candidate_read_macs','extra_value_candidate_linear_macs','extra_persistent_bytes'):
  assert m["context_resources"][k]==ref["context_resources"][k]
p=ROOT/"prereg/composite_d01_freeze.json";assert not p.exists();p.write_text(json.dumps(registry,indent=2)+chr(10))
print(p,sha(p))
