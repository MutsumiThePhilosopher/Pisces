#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=/tmp/p01-deps:.
# Sequential cohorts in one authorized slot; no auto-launch role/edge variant.
for variant in shallow ff idle; do
  for seed in 11 23 47; do
    case "$seed" in
    11) base=results/foundation/frozen-matrix-1KiB/seed11-988352be97cc.npz;;
    23) base=results/foundation/frozen-matrix-1KiB/seed23-51ce2dc85be7.npz;;
    47) base=results/foundation/frozen-matrix-1KiB/seed47-d4e7d3f81ecf.npz;;
    esac
    gate="results/confirm_g12_torch/gate-seed$seed.json"
    name="deliberation-$variant-2k-s$seed"
    case "$variant" in
      shallow) phase=query;kind=shallow; ticks="0"; pk=0;;
      ff) phase=query;kind=ff;ticks="0 4 8";pk=8;;
      idle) phase=idle;kind=recurrent;ticks="0 4 8";pk=8;;
    esac
    python ops/budget.py --name "$name" --threads 1 --wall 420 --cpu 420 -- python deliberation/run.py --phase "$phase" --kind "$kind" --foundation "$base" --gate-evidence "$gate" --seed "$seed" --steps 2000 --batch 32 --queries 4 --aux-queries 2 --hidden 64 --train-ticks $ticks --primary-k "$pk" --curriculum staged --dev-worlds 64 --threads 1 --seconds 300 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
    echo Finished "$name"
    tail -1 "results/deliberation_logs/$name.log"
  done
done
