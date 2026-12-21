#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-../env/venv/bin/python}"
if [[ -z "${PYTHON:-}" ]] && [[ ! -x "$PY" ]]; then PY=python; fi
mkdir -p raw
# one process at a time; 2 CPU threads; no model/API credentials
for family in cmm plastic; do
  for seed in 17 43 89; do
    for kind in full ext; do
      "$PY" probe_cells_exploratory.py --family "$family" --kind "$kind" --seed "$seed" --steps 240 --test-batches 8 --out "raw/${family}_${kind}_${seed}.json"
    done
    if [[ "$family" == plastic ]]; then
      "$PY" probe_cells_exploratory.py --family plastic --kind base --seed "$seed" --steps 240 --test-batches 8 --out "raw/plastic_base_${seed}.json"
    fi
  done
done
