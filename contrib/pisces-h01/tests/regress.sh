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
mkdir -p "$out/home" "$out/tmp" "$out/sys"
printf 'root:x:0:0:root:/root:/bin/bash\nagent:x:%s:%s:lab:/tmp/home:/bin/bash\n' \
    "$(id -u)" "$(id -g)" >"$out/sys/passwd"
printf 'root:x:0:\nagent:x:%s:\n' "$(id -g)" >"$out/sys/group"
printf '127.0.0.1 localhost\n' >"$out/sys/hosts"
date -u +%FT%TZ > "$out/start"
rc=0
env -i HOME=/tmp/home PATH=/usr/local/bin:/usr/bin:/bin LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    TZ=UTC USER=agent SHELL=/bin/bash SHELLM_ENV=local \
    bwrap --die-with-parent --unshare-all --ro-bind /usr /usr --symlink usr/bin /bin \
    --symlink usr/lib /lib --symlink usr/lib64 /lib64 --dir /etc \
    --ro-bind /etc/alternatives /etc/alternatives --ro-bind /etc/ld.so.cache /etc/ld.so.cache \
    --ro-bind "$out/sys/passwd" /etc/passwd --ro-bind "$out/sys/group" /etc/group \
    --ro-bind "$out/sys/hosts" /etc/hosts \
    --dev /dev --proc /proc --bind "$out" /tmp \
    --chdir /tmp/tree bash -c 'umask 022; exec tests/run-all.sh' > "$out/harness" 2>&1 || rc=$?
date -u +%FT%TZ > "$out/end"
echo "$rc" > "$out/rc"
grep -E '^(===== summary|failed:|passed:|  FAIL)' "$out/harness" || true
exit "$rc"
