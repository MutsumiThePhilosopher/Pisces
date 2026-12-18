#!/bin/bash
# New lab only. No live model or external transport. Leaves all data for inspection.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ $# != 1 || $1 != /* || -e $1 || -L $1 || $EUID = 0 ]]; then
    echo "Usage: examples/offline.sh /absolute/path/to/NEW_DIRECTORY (as a normal user)" >&2
    exit 2
fi
d=$1
export HEADLONG_H01_CONTROL="$d/private"
lab=admin/headlong-h01-lab
op=admin/headlong-h01-control
cli=bin/pisces-h01

"$lab" preflight | jq -ce 'select(.isolated_blocks)'
"$lab" init "$d" | jq -ce 'select(.enabled==false and .started==false) | {root,started,enabled}'
"$cli" status | jq -ce 'select(.projection=="absent") | {version,enabled,projection}'
printf '%s\n' '{"max_calls":8,"max_seconds":600,"max_output":1024}' |
    "$op" offline-budget >/dev/null
"$op" enable >/dev/null
"$op" sync | jq -ce 'select(.faults==0)'
printf '%s\n' '{"op":"entity","data":{"id":"material","kind":"object","label":"Sample"}}' |
    "$cli" world propose
printf '%s\n' '{"op":"predicate","data":{"name":"hue","types":["entity","text"]}}' |
    "$cli" world propose
claim='{"op":"claim","data":{"prop":{"predicate":"hue","args":[{"entity":"material"},"blue"]},"reason":"a provisional guess"}}'
query='{"prop":{"predicate":"hue","args":[{"entity":"material"},"blue"]}}'
evidence=$(printf '%s\n' "$claim" | "$cli" world propose | jq -er .id)
atom=$(printf '%s\n' "$query" | "$cli" world query | jq -er 'select(.status=="unknown") | .atom')
"$cli" belief explain "$atom" | jq -ce 'select(.status=="unknown") | {status,atom}'
jq -nc --arg id "$evidence" '{op:"withdraw",data:{withdraw:[$id],reason:"no reliable reading"}}' |
    "$cli" belief revise

# Forecast FIRST. The operator writes a real file and takes an independent reading.
printf '%s\n' '{"target":{"matcher":"file/v1","object":"report.txt","test":"exists"},"outcomes":["yes","no"],"probabilities":[0.15,0.85],"horizon_ms":60000}' |
    "$cli" predict register
printf 'local output\n' >"$d/ids/testfish/workdir/h01/report.txt"
printf '%s\n' '{"path":"report.txt"}' | "$op" probe
"$cli" predict list contradicted |
    jq -ce 'select(.counts.contradicted==1 and .metrics["file/v1/binary"].brier==0.7225) | {counts,metrics}'
"$lab" step "$d" | jq -ce 'select(.ok and (.context_receipts|length)==1)'
"$cli" inspect context |
    jq -ce 'select(.receipt and .prompt and .run) | {id,prompt,receipt,run,selected:.decision.selected}'
printf '%s\n' '{}' | "$cli" episode query | jq -ce '{episodes:length}'
digest=$("$cli" doctor | jq -er 'select(.ok and .runtime_ready and .checks.replay_matches) | .digest')
"$cli" replay independent.sqlite | jq -ce --arg want "$digest" 'select(.digest==$want)'
"$op" pause | jq -ce 'select(.budget.paused) | {paused:.budget.paused}'
"$op" disable | jq -ce 'select(.enabled==false) | {enabled}'
"$cli" doctor | jq -ce 'select(.ok and (.runtime_ready|not)) | {ok,enabled,runtime_ready,checks}'
