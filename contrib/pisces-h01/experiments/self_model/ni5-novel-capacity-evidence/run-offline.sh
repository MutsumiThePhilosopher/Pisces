#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
python=$(command -v python3)
TIMEFORMAT='elapsed=%R user=%U sys=%S'
{ time bwrap --unshare-all --die-with-parent --ro-bind / / --dev /dev --proc /proc \
  --size 285212672 --tmpfs /tmp --bind "$root/rebuild" /mnt --chdir "$root/handoff" --clearenv \
  --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv LANG C.UTF-8 --setenv HOME /tmp --setenv TMPDIR /tmp \
  --setenv PYTHONPATH nc/ni --setenv PYTHONHASHSEED 0 --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1 \
  -- /bin/bash -euo pipefail -c '
    python=$1
    sha256sum -c --quiet SHA256SUMS
    "$python" --version
    args=(--cond cond --parent parent --archive archive --out /mnt/cold)
    "$python" -B nc/ni/ni5_novel_layout_capacity.py --phase lock "${args[@]}"
    for name in freeze.json plans.jsonl.gz jobs.json links.json; do cmp "/mnt/cold/$name" "evidence/$name"; done
    echo "Four novel layout freeze artifacts match"
    "$python" -B nc/ni/ni5_novel_layout_capacity.py --phase settle "${args[@]}"
    "$python" -B nc/ni/verify_ni5_novel_layout_capacity.py "${args[@]}"
    "$python" -B nc/ni/verify_ni5_novel_layout_capacity.py --cold "${args[@]}"
    "$python" -B calibrate.py /mnt/cold cond parent archive
    "$python" -B check.py /mnt/cold evidence/stable-signature.json
  ' _ "$python" > "$root/rebuild/commands.log" 2>&1; } 2> "$root/rebuild/outer-resources.txt"
cat "$root/rebuild/commands.log"
