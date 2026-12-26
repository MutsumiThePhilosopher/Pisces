"""Match numerical plans, physical receipts and causal verdicts."""
import hashlib
import json
from pathlib import Path
import sys

STABLE=("freeze.json","plans.jsonl.gz","links.json","native.jsonl.gz","verified.json","causal-grid.json",
        "return-coverage-diagnostic.json","cold-subset.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def signatures(out):
    return {n:sha(out/n) for n in STABLE}


if __name__=="__main__":
    output,stable=map(Path,sys.argv[1:])
    if signatures(output)!=json.loads(stable.read_text()):
        raise SystemExit("stable native or numerical evidence changed")
    print(f"{len(STABLE)} stable artifacts match")
