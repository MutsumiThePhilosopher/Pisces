#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-../env/venv/bin/python}"
if [[ -z "${PYTHON:-}" ]] && [[ ! -x "$PY" ]]; then PY=python; fi
mkdir -p snapshot_results
for family in cmm plastic; do
  bundle="snapshot_results/$family"
  mkdir -p "$bundle"
  # Explicit synthetic canary, not actual history. This should be denied.
  printf 'fictional denied sentinel' > "$bundle/denied_history_canary.txt"
  "$PY" snapshot_probe.py encode --family "$family" --seed 17 --weights "raw/${family}_full_17.weights.npz" --bundle "$bundle" --result "snapshot_results/${family}_encode.npz"
  "$PY" snapshot_probe.py read --family "$family" --seed 17 --weights "raw/${family}_full_17.weights.npz" --bundle "$bundle" --result "snapshot_results/${family}_read.json"
done
"$PY" - <<'PY'
import json,numpy as np
for f in ('cmm','plastic'):
    got=json.load(open(f'snapshot_results/{f}_read.json'))
    exp=np.load(f'snapshot_results/{f}_encode.npz',allow_pickle=False)['scores']
    max_err=float(np.max(np.abs(exp-np.asarray(got["scores"]))))
    assert max_err==0 and got["history_canary_denied"] and got["socket_constructor_denied"]
    print(f, 'exact across-process logits restoration', max_err,got['state_bytes'],'bytes')
PY
