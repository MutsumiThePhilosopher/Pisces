set -eu
H=../contrib/pisces-h01/experiments/h05
(cd replay && timeout 100 python diagnose.py)
mkdir -p regression/review regression/results
sed "s|^P0=.*|P0=ROOT.parent/'replay'|" "$H"/p01/review/p0_numpy_checkpoint_regression.py > regression/review/check.py
python regression/review/check.py
python - <<'PY'
import json
d=json.load(open('regression/results/p0_numpy_checkpoint_regression.json'))
assert d['data_sha256']==json.load(open('../contrib/pisces-h01/experiments/h05/baselines/results_diagnostic/manifest.json'))['hashes']['test']
assert all(r['match_recorded_predictions']==512 for r in d['rows'])
PY
