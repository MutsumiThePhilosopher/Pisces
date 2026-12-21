#!/bin/sh
# Execute only when parent allocates training slot after role-edge comparison.
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=/tmp/p01-deps:.
base=results/foundation/frozen-matrix-1KiB/seed11-988352be97cc.npz
gate=results/confirm_g12_torch/gate-seed11.json
address="${1:-original}"
name="context-d01-$address-state-micro-s11"
python ops/budget.py --name "$name" --threads 1 --wall 180 --cpu 180 -- python deliberation/run_context_write.py --smoke --foundation "$base" --gate-evidence "$gate" --mode state --address "$address" --seed 11 --steps 100 --batch 32 --dev-worlds 16 --seconds 120 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
echo Finished "$name"; tail -1 "results/deliberation_logs/$name.log"
for mode in x_control state; do
 name="context-d01-$address-$mode-2k-s11"
 python ops/budget.py --name "$name" --threads 1 --wall 420 --cpu 420 -- python deliberation/run_context_write.py --foundation "$base" --gate-evidence "$gate" --mode "$mode" --address "$address" --seed 11 --steps 2000 --batch 32 --dev-worlds 64 --seconds 300 --out "results/$name" > "results/deliberation_logs/$name.log" 2>&1
 echo Finished "$name"; tail -1 "results/deliberation_logs/$name.log"
done
