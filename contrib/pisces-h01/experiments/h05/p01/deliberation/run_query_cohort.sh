#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=/tmp/p01-deps:.
for seed in 11 23 47; do
  case "$seed" in
  11) base=results/foundation/frozen-matrix-1KiB/seed11-988352be97cc.npz;;
  23) base=results/foundation/frozen-matrix-1KiB/seed23-51ce2dc85be7.npz;;
  47) base=results/foundation/frozen-matrix-1KiB/seed47-d4e7d3f81ecf.npz;;
  esac
  gate="results/confirm_g12_torch/gate-seed$seed.json"
  name="deliberation-query-recurrent-2k-s$seed"
  python ops/budget.py --name "$name" --threads 1 --wall 420 --cpu 420 -- python deliberation/run.py --phase query --kind recurrent --foundation "$base" --gate-evidence "$gate" --seed "$seed" --steps 2000 --batch 32 --queries 4 --aux-queries 2 --hidden 64 --train-ticks 0 4 8 --primary-k 8 --curriculum staged --dev-worlds 64 --threads 1 --seconds 300 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
  echo "Finished $name"
  tail -2 "results/deliberation_logs/$name.log"
done
