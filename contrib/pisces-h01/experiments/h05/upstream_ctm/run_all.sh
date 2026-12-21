#!/bin/sh
set -eu
cd "$(dirname "$0")"
steps="${1:-350}"
out="${2:-results}"
mkdir -p "$out" "$out/logs"
for seed in 0 1 2; do
  for trial in ctm:32 lstm:34 ff:132 ff:32; do
    model="${trial%%:*}"; width="${trial##*:}"
    python run_parity.py --model "$model" --width "$width" --seed "$seed" --steps "$steps" --out "$out/${model}_${width}_s${seed}.json" > "$out/logs/${model}_${width}_s${seed}.log" 2>&1
  done
done
