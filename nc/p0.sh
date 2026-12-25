set -eu
H=../contrib/pisces-h01/experiments/h05
mkdir -p replay
cp "$H"/baselines/*.py replay/
(cd replay && timeout 180 python run.py --out results)
