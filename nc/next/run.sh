#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${REC:?Private recovery directory required}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
python timing.py
python adjacency.py
python filler.py
python depth.py
python sources.py
python fit.py bench
python fit.py 11 23 47
python isolation.py
python eval_oss.py
python compare.py
python ranking.py
python closed.py
(
 cd hops
 python base.py
 python fit_hops.py
 python test_hops.py
 python score_hops.py
 python restart.py
)
(
 cd binding
 python common.py
 python sanity.py
 python train.py delta pool gru
 python evaluator.py
 python score.py
 python probes.py
 mkdir -p aux
 python aux_fit.py none edge value
 python aux_eval.py
 python side.py
 python sealed.py
)
python verify.py
