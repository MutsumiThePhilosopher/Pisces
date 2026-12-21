#!/bin/bash
# Fetch exact pinned public source; keep separate from deliverable. Re-run only if needed.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p source
for spec in 'continuous-memory-machines 2bdb6a4d9720aa5014cdb13fc9edcea701952fc7' 'plastic-rnns bbd20a0cefab40398e27b8118ecd2ed92d5729c0'; do
  read -r name commit <<< "$spec"
  if [[ ! -e "source/$name/.git" ]]; then
    git init -q "source/$name"
    git -C "source/$name" remote add origin "https://github.com/SakanaAI/$name"
    git -C "source/$name" fetch --depth=1 origin "$commit"
    git -C "source/$name" checkout --detach "$commit"
  fi
  test "$(git -C "source/$name" rev-parse HEAD)" = "$commit"
  git -C "source/$name" diff --quiet HEAD --
  test -z "$(git -C "source/$name" status --porcelain --untracked-files=no)"
done
