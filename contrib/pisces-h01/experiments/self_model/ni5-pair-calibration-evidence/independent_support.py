"""Audit source events acquired before the online wave experiments."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from independent_counts import records


def support_cost(root):
    layers = {}
    for layer in ('catalog', 'calibration', 'history'):
        totals = defaultdict(Counter)
        for row in records(root / f'{layer}.jsonl.gz'):
            result = row['result']
            assert not result['prewarm'] and len(result['children']) == 1
            reads = result['children'][0]['events']
            assert all(not item[-1] for item in reads)
            totals[row['world']].update(programs=1, source_reads=len(reads), source_bytes=sum(item[1] for item in reads))
        layers[layer] = totals
    return layers


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('result', type=Path)
    print(json.dumps(support_cost(cli.parse_args().result), indent=2, sort_keys=True))
