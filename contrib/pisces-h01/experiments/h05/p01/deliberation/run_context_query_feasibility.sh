#!/bin/sh
# parent dispatch only after independent composite whole gate; pass exact gate JSON.
set -eu
cd "$(dirname "$0")/..";export PYTHONPATH=/tmp/p01-deps:.
base=results/context-composite-role-state-4k-s47/weights.npz
gate="$1"
python - "$base" "$gate" <<'PY'
import json,hashlib,sys
from pathlib import Path
p,g=map(Path,sys.argv[1:])
m=json.loads(g.read_text())
if any(m.get(k)!="PASS" for k in ("G1","G2","D01","MIXED")) or m.get("foundation_sha256")!=hashlib.sha256(p.read_bytes()).hexdigest():
    raise SystemExit("exact composite whole foundation gate missing")
PY
for kind in shallow recurrent ff; do
 name="context-composite-query-feasibility-$kind-600-s47"
 python ops/budget.py --name "$name" --threads 1 --wall 150 --cpu 150 -- python deliberation/run_context_query.py --foundation "$base" --gate-evidence "$gate" --kind "$kind" --seed 47 --steps 600 --batch 32 --dev-worlds 64 --seconds 130 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
 echo Finished "$name";tail -1 "results/deliberation_logs/$name.log"
done
