#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=/tmp/p01-deps:.
base=results/foundation/frozen-matrix-1KiB/seed11-988352be97cc.npz
gate=results/confirm_g12_torch/gate-seed11.json
# Actual mixed microbench before four fixed developmental comparisons.
name=role-edge-identity-micro-s11
python ops/budget.py --name "$name" --threads 1 --wall 180 --cpu 180 -- python deliberation/run_edge_aux.py --smoke --foundation "$base" --gate-evidence "$gate" --address role --edge-label identity --seed 11 --steps 100 --batch 32 --dev-worlds 16 --seconds 120 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
echo Finished "$name"
tail -1 "results/deliberation_logs/$name.log"
for address in original role; do
  for edge in value_control identity; do
    name="role-edge-$address-$edge-2k-s11"
    python ops/budget.py --name "$name" --threads 1 --wall 420 --cpu 420 -- python deliberation/run_edge_aux.py --foundation "$base" --gate-evidence "$gate" --address "$address" --edge-label "$edge" --seed 11 --steps 2000 --batch 32 --dev-worlds 64 --seconds 300 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
    echo Finished "$name"
    tail -1 "results/deliberation_logs/$name.log"
    mode=delib
    if [ "$address" = role ]; then mode=role; fi
    python ops/budget.py --name "$name-retention" --threads 1 --wall 90 --cpu 90 -- python deliberation/retention_probe.py "results/$name/weights.npz" --mode "$mode" --k 0 --worlds 64 --out "results/$name/retention_K0.json" > "results/deliberation_logs/$name-retention.log" 2>&1
    python ops/budget.py --name "$name-alignment" --threads 1 --wall 90 --cpu 90 -- python deliberation/analyse_records.py "results/$name/weights.npz" --mode "$mode" --n 32 --k 8 --out "results/$name/record_alignment.json" > "results/deliberation_logs/$name-alignment.log" 2>&1
    echo Diagnostics complete "$name"
  done
done
