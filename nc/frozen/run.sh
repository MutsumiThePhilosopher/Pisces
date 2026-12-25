#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${REC:?Set REC to private recovery directory containing files/}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
python parity.py
python preflight.py
timeout 750 python train.py pre
timeout 750 python train.py init wide delta gru lstm pool none
python evaluate.py dev truth pre init wide delta gru lstm pool none
python interventions.py pre init
python native.py
python validate.py
python sealed.py
python evaluate.py confirm truth pre init wide delta gru lstm pool none
python scores.py
python supplement.py
python conflict.py
python position.py
python match.py
python block.py
python scratch.py
mkdir -p stream
timeout 550 python stream.py
python streamscore.py
timeout 240 python codec_dev.py
python codec_stats.py
python paths.py
python joint.py
python verify.py
