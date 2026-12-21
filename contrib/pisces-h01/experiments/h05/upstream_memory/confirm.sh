#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-../env/venv/bin/python}"
if [[ -z "${PYTHON:-}" ]] && [[ ! -x "$PY" ]]; then PY=python; fi
mkdir -p confirm
for family in cmm plastic; do
  for seed in 101 233 509; do
    for kind in full ext; do
      "$PY" probe_cells.py --family "$family" --kind "$kind" --seed "$seed" --steps 1000 --test-batches 16 --train-prefix 0xAA51 --test-prefix 0xD105 --out "confirm/${family}_${kind}_${seed}.json"
    done
    if [[ "$family" == plastic ]]; then
      "$PY" probe_cells.py --family plastic --kind base --seed "$seed" --steps 1000 --test-batches 16 --train-prefix 0xAA51 --test-prefix 0xD105 --out "confirm/plastic_base_${seed}.json"
    fi
  done
done
