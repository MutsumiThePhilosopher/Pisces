#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
: "${REC:?set REC to the private recovery root}"
for script in lib observe read factor probe confirm stats sealed bind_train bind_eval bind_stats supplement bind_sealed; do python "$script.py"; done
python match.py init lock gru
python match.py test
python match_stats.py
python revision.py
python -c 'import update; update.train()'
for script in update_eval update_stats extra margin; do python "$script.py"; done
python -c 'import support; support.fit()'
for script in support_eval support_stats support_sealed shift verify; do python "$script.py"; done
