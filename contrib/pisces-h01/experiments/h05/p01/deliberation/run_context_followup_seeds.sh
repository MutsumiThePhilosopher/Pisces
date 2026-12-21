#!/bin/sh
# Fixed same protocol for additional seeds, dispatched after seed11 in-family criterion.
set -eu
cd "$(dirname "$0")/..";export PYTHONPATH=/tmp/p01-deps:.
for s in 23 47; do
 case "$s" in
  23) base=results/foundation/frozen-matrix-1KiB/seed23-51ce2dc85be7.npz;;
  47) base=results/foundation/frozen-matrix-1KiB/seed47-d4e7d3f81ecf.npz;;
 esac
 gate="results/confirm_g12_torch/gate-seed$s.json"
 for mode in x_control state; do
   name="context-d01-original-$mode-2k-s$s"
   python ops/budget.py --name "$name" --threads 1 --wall 420 --cpu 420 -- python deliberation/run_context_write.py --foundation "$base" --gate-evidence "$gate" --mode "$mode" --address original --seed "$s" --steps 2000 --batch 32 --dev-worlds 64 --seconds 300 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
   python deliberation/context_json_normalize.py "results/$name"
   echo Finished "$name";tail -1 "results/deliberation_logs/$name.log"
 done
done
