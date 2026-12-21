#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -d upstream ]; then
    mkdir upstream
    tar xzf upstream-source-minimal.tar.gz -C upstream
fi
(cd upstream && sha256sum --check ../upstream_source_sha256.txt)
