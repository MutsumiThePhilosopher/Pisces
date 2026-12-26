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
mkdir "$output"
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
git rev-parse HEAD > "$output/candidate.txt"
git diff --quiet HEAD --
"$python" -B -c 'import platform, sqlite3; print(platform.python_version()); print(sqlite3.sqlite_version)' > "$output/runtime.txt"
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0
export PISCES_SELF_TRACE="$output/trajectory.jsonl"
TIMEFORMAT='wall_seconds=%R user_cpu_seconds=%U system_cpu_seconds=%S'
{ time "$python" -B -m unittest -v experiments.self_model.replay > "$output/trials.log" 2>&1; } 2> "$output/resources.txt"
"$python" -B -m experiments.self_model.score "$PISCES_SELF_TRACE" > "$output/score.json"
