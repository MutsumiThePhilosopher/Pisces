#!/bin/bash
set -euo pipefail

checkout=$(realpath "$1")
output=$(realpath -m "$2")
python=$(realpath "$3")
arm=$4
world=$5
mkdir "$output"

TIMEFORMAT='wall_seconds=%R launcher_user_seconds=%U launcher_system_seconds=%S'
{
  time bwrap --unshare-all --die-with-parent --ro-bind / / --dev /dev --proc /proc \
    --size 285212672 --tmpfs /tmp --bind "$output" /mnt \
    --chdir "$checkout/contrib/pisces-h01" --clearenv \
    --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv LANG C.UTF-8 \
    --setenv HOME /tmp --setenv TMPDIR /tmp --setenv PYTHONPATH .:tests \
    --setenv SHELLM_ENV local --setenv PYTHONHASHSEED 0 \
    --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 \
    -- "$python" -B -m experiments.shared_budget.run --arm "$arm" --world "$world" --output /mnt/result.json
} > "$output/stdout.log" 2> "$output/run.log"
