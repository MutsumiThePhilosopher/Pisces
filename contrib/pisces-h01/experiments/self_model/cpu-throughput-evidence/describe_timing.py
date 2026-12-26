"""Separate effective CPU concurrency from completed fixed work per second."""
import json
from pathlib import Path
from statistics import median
import sys


def describe(path):
    result = {}
    for row in map(json.loads, path.read_text().splitlines()):
        ranges = {}
        for width in (1, 2):
            blocks = [r['result'] for r in row['measurements'] if r['width'] == width]
            cpu = [sum(w['cpu_ns'] for w in b['jobs']) for b in blocks]
            wall = [b['end_ns']-b['start_ns'] for b in blocks]
            ranges[width] = dict(cpu_ms=median(cpu)/1e6, wall_ms=median(wall)/1e6,
                                 actual_parallelism=median(c/w for c,w in zip(cpu,wall,strict=True)))
        result[row['arm']] = ranges
    return result


if __name__ == '__main__':
    print(json.dumps({Path(name).parent.name:describe(Path(name)) for name in sys.argv[1:]}, indent=2, sort_keys=True))
