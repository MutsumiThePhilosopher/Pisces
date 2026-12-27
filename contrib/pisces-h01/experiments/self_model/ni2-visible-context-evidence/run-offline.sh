#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
python=${PISCES_PYTHON:-$(command -v python3)}
engine=$1
source=$2
wheels=$3
mkdir -p "$root/rebuild/$engine"
TIMEFORMAT='elapsed=%R user=%U sys=%S'
{ time bwrap --unshare-all --die-with-parent --ro-bind / / --dev /dev --proc /proc \
    --size 285212672 --tmpfs /tmp --bind "$root/rebuild/$engine" /mnt --chdir "$root/handoff" --clearenv \
    --setenv PATH /usr/local/bin:/usr/bin:/bin --setenv LANG C.UTF-8 --setenv HOME /tmp --setenv TMPDIR /tmp \
    --setenv SDL_AUDIODRIVER dummy --setenv SDL_VIDEODRIVER dummy --setenv PYGAME_HIDE_SUPPORT_PROMPT 1 \
    --setenv PYTHONHASHSEED 0 --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv MKL_NUM_THREADS 1 \
    -- /bin/bash -euo pipefail -c '
    python=$1
    engine=$2
    source=$3
    wheels=$4
    sha256sum -c --quiet SHA256SUMS
    "$python" -B - "$engine" "$wheels" << "PY"
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
root=Path(sys.argv[2])
pins=json.loads((Path("evidence")/sys.argv[1]/"freeze.json").read_text())["runtime"]["wheels"]
paths=[]
for name,wanted in sorted(pins.items()):
    item=root/name
    with item.open("rb") as f:
        assert file_digest(f,"sha256").hexdigest()==wanted,name
    paths.append(str(item))
subprocess.run([sys.executable,"-B","-m","pip","--disable-pip-version-check","install","--no-index",
               "--no-deps","--no-compile","--target","/mnt/deps",*paths],check=True)
PY
    export PYTHONPATH=/mnt/deps
    "$python" --version
    args=(--engine "$engine" --source "$source" --wheels "$wheels")
    "$python" -B nc/ni/visible_context_reliability.py "${args[@]}" --commitment "$(cat commitment)" /mnt/cold
    cmp /mnt/cold/freeze.json "evidence/$engine/freeze.json"
    echo "Frozen simulator, wheels and state match"
    "$python" -B nc/ni/visible_context_reliability.py "${args[@]}" --seed-file holdout.seed /mnt/cold
    "$python" -B nc/ni/verify_visible_context_reliability.py "${args[@]}" /mnt/cold
    "$python" -B nc/ni/audit_visible_context_wrong_cue.py "${args[@]}" /mnt/cold
    "$python" -B check.py /mnt/cold "evidence/$engine/stable-signature.json"
  ' _ "$python" "$engine" "$source" "$wheels"; } > "$root/rebuild/$engine/commands.log" 2> "$root/rebuild/$engine/outer-resources.txt"
tail -7 "$root/rebuild/$engine/commands.log"
