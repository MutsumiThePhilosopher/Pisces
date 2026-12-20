"""Rebuild the two reference merge tables from pinned data. No download or executable model."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import zlib

OPENAI = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
FLASH = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf"


def checked(file, expected):
    raw = file.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("source digest mismatch")
    return raw


def openai(raw):
    for i, line in enumerate(raw.splitlines()):
        seq, rank = line.split()
        if i != int(rank):
            raise ValueError("noncontiguous rank")
        value = base64.b64decode(seq, validate=True)
        yield bytes([len(value)]) + value


def flash(raw):
    # Inverse of the byte-alphabet transform used in the reference JSON.
    normal = [*range(33,127), *range(161,173), *range(174,256)]
    other = [i for i in range(256) if i not in normal]
    inv = {chr(i):i for i in normal}
    inv.update({chr(i+256):v for i,v in enumerate(other)})
    obj = json.loads(raw)["model"]
    for i, merge in enumerate(obj["merges"]):
        left, right = merge.split(" ")
        if obj["vocab"][left + right] != i + 259:
            raise ValueError("rank changed")
        value = bytes(inv[c] for c in left + right)
        yield bytes([len(value),len(left)]) + value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    for label,rows in [
            ("o200k",openai(checked(args.sources/"o200k_base.tiktoken",OPENAI))),
            ("flash",flash(checked(args.sources/"deepseek-v4.json",FLASH)))]:
        data = b"".join(rows)
        out = zlib.compress(data,9)
        print(label,len(data),hashlib.sha256(data).hexdigest(),len(out))
        (args.destination/(label+".bpe.z")).write_bytes(out)


if __name__ == "__main__":
    main()
