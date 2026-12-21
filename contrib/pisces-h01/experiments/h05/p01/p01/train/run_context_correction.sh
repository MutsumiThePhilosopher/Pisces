#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH=/tmp/p01-deps:$PWD
export OMP_NUM_THREADS=1
for seed in 617 641 689; do
  python -m p01.train.context_fast_adaptation train --kind fast --seed "$seed" --steps 2000 --batch 32 --threads 1 --max-wall 240 --max-cpu 240 --out "p01/results/context_correction/fast_$seed"
done
