"""Fetch approved public embedding assets by immutable revision. No remote code."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

MODELS = {
    "small": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "large": ("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b"),
}
COMMON = ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")
WEIGHTS = {
    "small": ("model.safetensors",),
    "large": ("model.safetensors.index.json", "model-00001-of-00002.safetensors",
              "model-00002-of-00002.safetensors"),
}


def manifest(size, metadata):
    name, revision = MODELS[size]
    if metadata["id"] != name or metadata["sha"] != revision:
        raise ValueError("wrong revision")
    assets = {s["rfilename"]: s for s in metadata["siblings"]}
    for fn in COMMON + WEIGHTS[size]:
        item = assets[fn]
        if fn.endswith(".safetensors") and "lfs" not in item:
            raise ValueError("missing tensor digest")
        alg, expected = ("sha256", item["lfs"]["sha256"]) if "lfs" in item else ("sha1", item["blobId"])
        yield fn, item["size"], alg, expected


def verify(file, length, alg, expected):
    if file.stat().st_size != length:
        raise ValueError("wrong size for "+file.name)
    h = hashlib.new(alg)
    if alg == "sha1":
        h.update(f"blob {length}\0".encode())
    with file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError("hash mismatch for "+file.name)


def retrieve(url, path):
    subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15", "--max-time", "2400",
                    "--proto", "=https", "--proto-redir", "=https", "-o", path, url], check=True)


def fetch(size, folder, metadata=None):
    name, revision = MODELS[size]
    folder.mkdir(exist_ok=True, mode=0o700)
    if not metadata:
        metadata = folder/"revision.json"
        retrieve(f"https://huggingface.co/api/models/{name}/revision/{revision}?blobs=true", metadata)
    files = list(manifest(size, json.loads(metadata.read_bytes())))
    needed = sum(n for fn, n, _, _ in files if not (folder/fn).exists())
    if needed + (2 << 30) > shutil.disk_usage(folder).free:
        raise ValueError("not enough space to keep a 2 GiB reserve")
    for fn, length, alg, expected in files:
        target = folder/fn
        path = target
        if not target.exists():
            path = folder/(fn+".partial")
            retrieve(f"https://huggingface.co/{name}/resolve/{revision}/{fn}", path)
        verify(path, length, alg, expected)
        if path != target:
            path.rename(target)
        print(fn, length, "verified", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    fetch(sys.argv[1], *map(Path, sys.argv[2:]))
