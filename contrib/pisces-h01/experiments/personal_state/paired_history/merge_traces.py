"""Preserve the initial run and replace declared rerun records by exact key."""
import argparse
import json
from pathlib import Path


def key(row):
    return row["world"], row["arm"], row["branch"], row["fault"]


def records(paths):
    indexed = {}
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            trial = key(row)
            if trial in indexed:
                raise ValueError(f"duplicate trial {trial}")
            indexed[trial] = row
    return indexed


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("initial", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("reruns", type=Path, nargs="+")
    args = cli.parse_args()
    original, reruns = records([args.initial]), records(args.reruns)
    # The declared rerun is the entire taskless stratum, full and
    # exchanged inquiry positives/negatives, and all four safety faults.
    expected = {k for k in original if k[0]=="taskless" or k[3] is not None
                or k[0]=="inquiry" and k[1] in ("full","swapped")}
    if set(reruns) != expected or any("error" in r for r in reruns.values()):
        raise ValueError("missing, unexpected or failed rerun")
    original.update(reruns)
    with args.output.open("x", encoding="utf-8") as target:
        for row in original.values():
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=target)


if __name__ == "__main__":
    main()
