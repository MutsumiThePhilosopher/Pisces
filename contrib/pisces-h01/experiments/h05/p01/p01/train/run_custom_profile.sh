#!/bin/bash
# Invoke only via operator/root-authorized shared budget lease.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY="${PYTHON:-python}"
for kind in fast gru_bytes; do
    "$PY" -m p01.train.fast_adaptation train --kind "$kind" --seed 617 --steps 100 --batch 32 --threads 1 \
        --max-wall 120 --max-cpu 120 --out "p01/results/custom_adaptation/profile_${kind}_617"
done
