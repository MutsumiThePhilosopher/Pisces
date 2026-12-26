"""Recompute newly catalogued source Brier scores from raw empty-wave events."""
import argparse
from collections import Counter, defaultdict
import json
from math import fsum
from pathlib import Path

from independent_counts import records


ARMS = {'correct': 0, 'additive': 7}
BATCH_SIZE = 16
ACTION_WIDTH = 96


def measure(root):
    inventory = json.loads((root / 'inventory.json').read_text())
    links = {(world, seed, trial): arms['empty']
             for world, seed, trial, arms in json.loads((root / 'links.json').read_text())}
    relevant = set(links.values())
    reads = {}
    for row in records(root / 'executions.jsonl.gz'):
        if row['key'] in relevant:
            readers = row['result']['children']
            assert len(readers) == 3
            reads[row['key']] = Counter(path for child in readers for path in {event[0] for event in child['events']})
    scores = defaultdict(list)
    counts = Counter()
    additions = {}
    for world, actions in inventory['actions'].items():
        probe = {item['path'] for item in inventory['probe'][world]}
        additions[world] = [(index, item['path']) for index, item in enumerate(actions) if item['path'] not in probe]
    for batch in records(root / 'forecasts.jsonl.gz'):
        world, seed, offset = batch['world'], batch['seed'], batch['offset']
        values = batch['trace']['result']['logits']
        for trial in range(batch['count']):
            observed = reads[links[world, seed, offset + trial]]
            for name, arm in ARMS.items():
                row = (arm * BATCH_SIZE + trial) * ACTION_WIDTH
                for index, source in additions[world]:
                    probability = values[row + index]
                    assert 0.0 <= probability <= 1.0
                    positive = observed[source]
                    scores[world, name].append(positive * (1 - probability) ** 2 + (3 - positive) * probability ** 2)
                    counts[world, name] += 3
    return {world: {name: {'brier': fsum(scores[world, name]) / counts[world, name],
                           'binary_observations': counts[world, name]} for name in ARMS}
            for world in sorted(additions)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    print(json.dumps(measure(parser.parse_args().result), indent=2, sort_keys=True))
