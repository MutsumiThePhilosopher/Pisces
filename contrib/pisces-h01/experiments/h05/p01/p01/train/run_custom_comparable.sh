#!/bin/bash
# Root-directed one-slot sequence after profile review. Budget supervisor required.
# Optional final positional steps are locked by root before launch, default 2000.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY="${PYTHON:-python}"
steps="${1:-2000}"
for seed in 617 641 689; do
    for kind in fast gru_bytes; do
        "$PY" -m p01.train.fast_adaptation train --kind "$kind" --seed "$seed" --steps "$steps" --batch 32 --threads 1 \
           --max-wall 300 --max-cpu 300 --out "p01/results/custom_adaptation/final_${kind}_${seed}"
    done
done
