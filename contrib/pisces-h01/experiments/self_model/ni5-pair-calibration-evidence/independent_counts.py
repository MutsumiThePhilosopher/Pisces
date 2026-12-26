"""Count unique executable waves and independently total physical costs per arm."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path


ZERO = (
    'zero', 'zero_unpriced', 'zero_bytes', 'zero_bytes_unpriced',
    'zero_count', 'zero_count_unpriced', 'zero_16000', 'zero_16000_unpriced',
    'zero_adaptive', 'zero_selected', 'zero_selected_priced', 'zero_additive',
)


def records(path):
    with gzip.open(path, 'rt') as source:
        yield from map(json.loads, source)


def costs(root):
    ledger = {}
    for row in records(root / 'executions.jsonl.gz'):
        key, wave = row['key'], row['result']
        assert key not in ledger and len(wave['children']) == 3
        warm = [item[1] for item in wave['prewarm']]
        foreground = [size for child in wave['children'] for _, size, _, hit in child['events'] if not hit]
        ledger[key] = dict(
            foreground_bytes=sum(foreground), foreground_reads=len(foreground),
            prewarm_bytes=sum(warm), prewarm_reads=len(warm),
            combined_bytes=sum(foreground) + sum(warm), combined_reads=len(foreground) + len(warm),
        )
    return ledger


def audit(root):
    ledger = costs(root)
    totals = defaultdict(lambda: defaultdict(Counter))
    windows = Counter()
    shadows = json.loads((root / 'links.json').read_text())
    for world, _, _, arms in shadows:
        empty = ledger[arms['empty']]
        assert empty['prewarm_reads'] == empty['prewarm_bytes'] == 0
        windows[world] += 1
        for arm, key in arms.items():
            totals[world][arm].update(ledger[key])
    worlds = {}
    for world, arms in sorted(totals.items()):
        empty = arms['empty']
        winners = {metric: min(ZERO, key=lambda arm: (arms[arm][metric], arm)) for metric in empty}
        gains = {
            metric: 100.0 * (arms[winners[metric]][metric] - arms['correct'][metric]) / empty[metric]
            for metric in ('foreground_bytes', 'foreground_reads', 'combined_bytes', 'combined_reads')
        }
        compared = {
            metric: 100.0 * (empty[metric] - arms['correct'][metric]) / empty[metric]
            for metric in ('combined_bytes', 'combined_reads')
        }
        equal_weight = {
            metric: 100.0 * (arms['additive'][metric] - arms['correct'][metric]) / empty[metric]
            for metric in ('foreground_bytes', 'foreground_reads', 'combined_bytes', 'combined_reads')
        }
        worlds[world] = dict(windows=windows[world], totals=arms,
                             per_axis_best_zero=winners, strongest_zero_gain_points=gains,
                             combined_gain_percent_vs_empty=compared, matched_weight_points=equal_weight)
    return dict(unique_waves=len(ledger), child_executions=3 * len(ledger),
                unique_wave_physical_totals={metric: sum(cost[metric] for cost in ledger.values())
                                             for metric in next(iter(ledger.values()))}, worlds=worlds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    print(json.dumps(audit(parser.parse_args().result), indent=2, sort_keys=True))
