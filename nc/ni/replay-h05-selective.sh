#!/bin/bash
set -euo pipefail

repo=$(cd "$(dirname "$0")/../.." && pwd)
output=$(realpath -m "$1")
python=$(realpath "$2")
trial=nc/ni/results/development/h05-selective-observation-v1
cd "$repo"
sha256sum --check --quiet nc/ni/H05-SELECTIVE-PEER.sha256
mkdir "$output"

bwrap --unshare-all --die-with-parent --ro-bind / / --dev /dev --proc /proc \
  --size 536870912 --tmpfs /tmp --bind "$output" /mnt --chdir "$repo" --clearenv \
  --setenv HOME /tmp --setenv TMPDIR /tmp --setenv LANG C.UTF-8 \
  --setenv PATH "$(dirname "$python"):/usr/bin:/bin" \
  --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 -- \
  /bin/bash -euo pipefail -c '
    python=$1
    trial=$2
    parents=(
      nc/ni/results/development/h05-read-freshness-pilot-v1
      nc/ni/results/development/h05-native-receipt-alignment-v1
      nc/ni/results/development/h05-receipt-contrastive-routing-v1
      nc/ni/results/development/h05-receipt-view-invariance-v1
    )
    "$python" -B nc/ni/h05_selective_observation_trial.py freeze /mnt/replay "${parents[@]}" "$trial/holdout.commitment"
    "$python" -B nc/ni/h05_selective_observation_trial.py run /mnt/replay "${parents[@]}" "$trial/holdout.seed"
    "$python" -B nc/ni/verify_h05_selective_observation_trial.py /mnt/replay "${parents[@]}" "$trial/holdout.seed"
    cmp /mnt/replay/stable-signature.json "$trial/stable-signature.json"
    cd /mnt/replay
    jq -r "to_entries[] | [.value, .key] | @tsv" stable-signature.json | sha256sum --check
  ' bash "$python" "$trial"
