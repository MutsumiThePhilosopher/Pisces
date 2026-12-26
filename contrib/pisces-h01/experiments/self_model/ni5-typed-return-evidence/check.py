"""Compare frozen design, physical read receipts and independent verdicts."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

STABLE = ("freeze.json", "jobs.json", "links.json", "native.jsonl.gz", "verified.json",
          "causal-grid.json", "cold-subset.json")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def signatures(out):
    return {name: sha(out / name) for name in STABLE}


if __name__ == "__main__":
    output, signature = map(Path, sys.argv[1:])
    if signatures(output) != json.loads(signature.read_text()):
        raise SystemExit("stable native or numerical evidence changed")
    print(f"{len(STABLE)} stable artifacts match")
