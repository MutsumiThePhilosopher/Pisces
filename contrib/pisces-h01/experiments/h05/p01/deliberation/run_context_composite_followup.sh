#!/bin/sh
# Conditional only if weak-seed47 fixed composite development qualifies, and parent dispatches.
set -eu
cd "$(dirname "$0")/..";export PYTHONPATH=/tmp/p01-deps:.
if [ "$#" -eq 0 ]; then set -- 11 23; fi
for s in "$@"; do
 # Accept one seed per argument; parent chooses immutable cohort scope.
 case "$s" in
  11) base=results/foundation/frozen-matrix-1KiB/seed11-988352be97cc.npz;;
  23) base=results/foundation/frozen-matrix-1KiB/seed23-51ce2dc85be7.npz;;
  *) echo "usage: pass seed11 and/or seed23 separately" >&2; exit 2;;
 esac
 gate="results/confirm_g12_torch/gate-seed$s.json"
 for mode in x_control state; do
  name="context-composite-role-$mode-4k-s$s"
  python ops/budget.py --name "$name" --threads 1 --wall 600 --cpu 600 -- python deliberation/run_context_composite.py --foundation "$base" --gate-evidence "$gate" --address role --mode "$mode" --seed "$s" --steps 4000 --batch 32 --dev-worlds 64 --seconds 480 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
  echo Finished "$name";tail -1 "results/deliberation_logs/$name.log"
  python ops/budget.py --name "$name-retention" --threads 1 --wall 90 --cpu 90 -- python deliberation/context_retention_probe.py "results/$name/weights.npz" --out "results/$name/retention_K0.json" > "results/deliberation_logs/$name-retention.log" 2>&1
  echo Retention "$name";tail -1 "results/deliberation_logs/$name-retention.log"
 done
done
