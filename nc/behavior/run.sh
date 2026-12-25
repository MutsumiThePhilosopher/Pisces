#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
for pair in source:preflight micro:micro extract:extract evaluate:eval sealed:sealed score:score calibrate:cal cross:cross; do
  python "${pair%:*}.py" >"${pair#*:}.log"
done
python finalize.py
