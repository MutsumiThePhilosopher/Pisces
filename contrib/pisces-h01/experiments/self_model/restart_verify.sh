#!/usr/bin/env bash
set -eu

if [ "$#" -ne 2 ]; then
  printf '%s\n' "Usage: $0 /absolute/path/to/python /absolute/path/to/new-evidence-dir" >&2
  exit 2
fi

python=$1
output=$2
case "$python:$output" in
  /*:/*) ;;
  *) printf '%s\n' 'Use absolute paths.' >&2; exit 2 ;;
esac
test -x "$python"
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
git diff --quiet HEAD --
mkdir "$output"
git rev-parse HEAD > "$output/candidate.txt"
"$python" -B -c 'import platform, sqlite3; print(platform.python_version()); print(sqlite3.sqlite_version)' > "$output/runtime.txt"
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PISCES_RESTART_TRACE="$output/trajectory.jsonl"
TIMEFORMAT='wall_seconds=%R user_cpu_seconds=%U system_cpu_seconds=%S'
{ time "$python" -B tests/reap.py "$python" -B -m unittest -v \
    experiments.self_model.restart_trials test_h02_soma test_workspace > "$output/trials.log" 2>&1; } 2> "$output/resources.txt"
"$python" -B -m experiments.self_model.restart_score "$PISCES_RESTART_TRACE" > "$output/score.json"
