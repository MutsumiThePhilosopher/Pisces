#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
H=../contrib/pisces-h01/experiments/h05
if [ "${1:-check}" = check ]; then
  sha256sum -c --quiet SHA256SUMS
  (cd "$H/p01" && sha256sum -c --quiet PUBLIC_FILES_SHA256SUMS)
  python tests.py
  python compare.py
  python audit.py
  exit
fi
test "$1" = rerun
D=$(mktemp -d)
mkdir -p "$D/nc/replica" "$D/contrib/pisces-h01/experiments"
cp -R "$H" "$D/contrib/pisces-h01/experiments/"
cp *.py *.sh COMMITMENT "$D/nc/"
cp replica/verify.py replica/reveal.json "$D/nc/replica"
echo "$D/nc"
cd "$D/nc"
python bench.py
bash p0.sh
python compare.py
python "$H/harness/run_closed.py" --base replay --results p0closed
bash diagnose.sh
timeout 900 python train.py > curves.jsonl
python score.py
python replica/verify.py
python length.py
python tests.py
python closed.py
python audit.py
python idle.py
python oss.py
python doctest_check.py
python lexical.py
python residue.py
python gate.py
python unit_test.py
python unit_closed.py
