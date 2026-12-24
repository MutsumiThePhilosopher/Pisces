#!/bin/sh
# Run from this directory in a fresh Linux amd64 Debian 13 research environment.
# Downloads exact public packages; never installs systemwide.
set -eu
mkdir -p lynx-deb chromium-deb
curl -fL --max-time 120 -o lynx-deb/lynx.deb https://deb.debian.org/debian/pool/main/l/lynx/lynx_2.9.2-1_amd64.deb
(cd lynx-deb; echo 'af1a6c36021093634e229ecaf34428143287fef9f9fb0d111b54d88059000cba  lynx.deb' | sha256sum -c; dpkg-deb -x lynx.deb root)
v=156.0.8078.159-1~deb13u1
base=https://security.debian.org/debian-security/pool/updates/main/c/chromium
curl -fL --max-time 300 -o chromium-deb/shell.deb "$base/chromium-headless-shell_${v}_amd64.deb"
curl -fL --max-time 300 -o chromium-deb/common.deb "$base/chromium-common_${v}_amd64.deb"
(cd chromium-deb
printf '%s\n' '496deb568e17afb86ffa43f3e248c8f8cd9dc36fad20a48d47a3c520e0d78733  shell.deb' '7264f9917907ecb3494f75d4a1b854afe53e5c2727c39dcab7aefa1c8ab6e780  common.deb' | sha256sum -c
dpkg-deb -x shell.deb root
dpkg-deb -x common.deb root)
