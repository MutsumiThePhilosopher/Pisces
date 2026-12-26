#!/usr/bin/env bash
# The fixed worlds are reused across parallel processes, not modified in place.
set -euo pipefail
case "${1:-}" in
    /*) out=$1 ;;
    *) printf '%s\n' 'usage: bash verify.sh /absolute/new-output-directory [parallel-workers]' >&2; exit 2 ;;
esac
workers=${2:-3}
case "$workers" in
    1|2|3|4) ;;
    *) printf '%s\n' 'workers must be between 1 and 4' >&2; exit 2 ;;
esac
cd "$(dirname "$0")"
sha256sum -c INPUTS.sha256
mkdir "$out"
cd ../../..
export PYTHONPATH=.:tests SHELLM_ENV=local PYTHONHASHSEED=0
set +e
printf '%s\n' full swapped clear portrait reminder no_broadcast unrelated_swap safety |
    xargs -P "$workers" -I '{}' bash -c '
        output=$1; arm=$2
        if [ "$arm" = safety ]; then
            set -- --faults --world none
        else
            set -- --arm "$arm"
        fi
        python3 -B tests/reap.py python3 -B -m experiments.personal_state.paired_history.run             "$output/$arm" "$@" > "$output/$arm.log" 2>&1
    ' ps04 "$out" '{}'
runs=$?
set -e
for arm in full swapped clear portrait reminder no_broadcast unrelated_swap safety; do
    if [ -f "$out/$arm/trace.jsonl" ]; then
        cat "$out/$arm/trace.jsonl"
    fi
done > "$out/trace.jsonl"
python3 -B -m experiments.personal_state.paired_history.score "$out/trace.jsonl" "$out/score.json"
if [ "$runs" -ne 0 ]; then
    exit "$runs"
fi
python3 -B -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["engineering"] != "PASS")' "$out/score.json"
