#!/bin/sh
set -eu
cd "$(dirname "$0")/..";export PYTHONPATH=/tmp/p01-deps:.
base=results/foundation/frozen-matrix-1KiB/seed47-d4e7d3f81ecf.npz;gate=results/confirm_g12_torch/gate-seed47.json
name=context-composite-role-state-micro-s47
python ops/budget.py --name "$name" --threads 1 --wall 180 --cpu 180 -- python deliberation/run_context_composite.py --smoke --foundation "$base" --gate-evidence "$gate" --address role --mode state --seed 47 --steps 100 --batch 32 --dev-worlds 16 --seconds 120 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
echo Finished "$name";tail -1 "results/deliberation_logs/$name.log"
for mode in x_control state; do
  name="context-composite-role-$mode-4k-s47"
  python ops/budget.py --name "$name" --threads 1 --wall 600 --cpu 600 -- python deliberation/run_context_composite.py --foundation "$base" --gate-evidence "$gate" --address role --mode "$mode" --seed 47 --steps 4000 --batch 32 --dev-worlds 64 --seconds 480 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
  echo Finished "$name";tail -1 "results/deliberation_logs/$name.log"
  python ops/budget.py --name "$name-retention" --threads 1 --wall 90 --cpu 90 -- python deliberation/context_retention_probe.py "results/$name/weights.npz" --out "results/$name/retention_K0.json" > "results/deliberation_logs/$name-retention.log" 2>&1
  echo Retention "$name";tail -1 "results/deliberation_logs/$name-retention.log"
done
