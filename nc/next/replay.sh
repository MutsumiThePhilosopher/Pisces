#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
python isolation.py
python eval_oss.py
python compare.py
python ranking.py
python closed.py
(
 cd hops
 python test_hops.py
 python score_hops.py
 python restart.py
)
(
 cd binding
 python evaluator.py
 python score.py
 python probes.py
 python aux_eval.py
 python side.py
 python sealed.py
)
python verify.py
