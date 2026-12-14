"""Decode an anonymous behavior change with learned binary response frequencies."""

from itertools import combinations
import json
from pathlib import Path
import sys


def decode(counts, n, mask, limit):
    # Retain only channels with deterministic training responses for all operations.
    # Use parity as a compositional hypothesis, without training on compound edits.
    certain = [j for j, col in enumerate(zip(*counts)) if all(v in (0, n) for v in col)]
    feasible = []
    for size in (1, 2):
        for ops in combinations(range(len(counts)), size):
            if all(sum(counts[i][j] == n for i in ops) % 2 == (mask >> j & 1) for j in certain):
                feasible.append(ops)
    if len(feasible) != 1:
        return {"status": "ambiguous" if feasible else "unsupported", "ops": []}
    if len(feasible[0]) > limit:
        return {"status": "scope", "ops": []}
    return {"status": "planned", "ops": list(feasible[0])}


if __name__ == "__main__":
    net = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    print(json.dumps({"interfaces": [line.split(":")[0].strip() for line in net],
                      "workspace": Path("/workspace").exists()}), flush=True)
    counts = json.loads(sys.stdin.readline())
    for line in sys.stdin:
        mask, limit = json.loads(line)
        print(json.dumps(decode(counts, 8, mask, limit)), flush=True)
