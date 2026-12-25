#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
python baseline.py
python oss.py
python oss_score.py
python evaluate.py
python score.py
python sealed.py
python verify.py
python correct.py
python fixed_eval.py
python fixed_score.py
python fixed_seal.py
python fixed_verify.py

python fork.py
python span.py
python native.py
python pad.py
python density.py
python audit_extra.py
