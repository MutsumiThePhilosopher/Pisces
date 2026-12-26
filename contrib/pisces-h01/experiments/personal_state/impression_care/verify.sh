#!/usr/bin/env bash
# Run only in a local test environment that permits the existing Broker's Unix sockets.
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
printf '%s\n' full swapped clear portrait no_broadcast unrelated_swap safety |
    xargs -P "$workers" -I '{}' bash -c '
        output=$1
        arm=$2
        if [ "$arm" = safety ]; then
            set -- --faults
        else
            set -- --arm "$arm"
        fi
        python3 -B tests/reap.py python3 -B -m experiments.personal_state.impression_care.run \
            "$output/$arm" "$@" > "$output/$arm.log" 2>&1
    ' ps04 "$out" '{}'
runs=$?
set -e
for arm in full swapped clear portrait no_broadcast unrelated_swap safety; do
    cat "$out/$arm/trace.jsonl"
done > "$out/trace.jsonl"
python3 -B -m experiments.personal_state.impression_care.score "$out/trace.jsonl" "$out/score.json"
exit "$runs"
