#!/usr/bin/env bash
# Full native harness in its own PID and network namespaces on a Linux guest.
# Clone the exact local HEAD into a new disposable tree. No remote or identity.
set -euo pipefail
repo=$(cd "${1:?checkout}" && pwd -P)
out=${2:?new results directory}
mkdir -m 700 "$out"
out=$(cd "$out" && pwd -P)
git -C "$repo" rev-parse HEAD > "$out/sha"
git -C "$repo" status -sb > "$out/status"
git clone --quiet --single-branch --no-local "$repo" "$out/tree"
test "$(git -C "$out/tree" rev-parse HEAD)" = "$(cat "$out/sha")"
mkdir -p "$out/home" "$out/tmp"
date -u +%FT%TZ > "$out/start"
rc=0
env -i HOME=/tmp/home PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    TZ=UTC USER=agent SHELL=/bin/bash SHELLM_ENV=local \
    bwrap --die-with-parent --unshare-all --ro-bind /usr /usr --symlink usr/bin /bin \
    --symlink usr/lib /lib --symlink usr/lib64 /lib64 --ro-bind /etc /etc \
    --dev /dev --proc /proc --bind "$out" /tmp \
    --chdir /tmp/tree bash -c 'umask 022; exec tests/run-all.sh' > "$out/harness" 2>&1 || rc=$?
date -u +%FT%TZ > "$out/end"
echo "$rc" > "$out/rc"
grep -E '^(===== summary|failed:|passed:|  FAIL)' "$out/harness" || true
exit "$rc"
