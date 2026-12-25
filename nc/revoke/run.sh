#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export REC="${REC:?set REC to authorized recovery root}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
run_stage() {
  python "$1.py" >"$2.log" 2>"$2.err"
}
run_stage common_r micro
run_stage cases dev
python metrics.py dev
run_stage train train
run_stage evaluate test
python metrics.py test
python effects.py
python flag.py
for stage in residue sealed paths calibration transfer outside nuisance corrected; do run_stage "$stage" "$stage"; done
python verify.py | tee verify.log
python archive.py
