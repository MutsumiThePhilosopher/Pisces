"""Audit byte assignment and paired effects from the frozen native NI2 receipts."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)


def check_payloads(cues, target):
    payloads = target['payloads']
    widths = (8, 8, 8, 8, 4, 4, 4, 4)
    offsets = (0, 8, 16, 24, 32, 36, 40, 44)
    assert sorted(cues[:4]) == list(range(4)) and sorted(cues[4:]) == list(range(4, 8))
    assert all(len(payload) == sum(widths) + 1 for payload in payloads.values())
    assert payloads['zero/8'] == [136] * 48 + [128]
    protected, swapped = payloads['protected/8'], payloads['swapped/8']
    assert protected[-1] == swapped[-1] == 128
    for index, source in enumerate(cues):
        destination = cues[4 * (index // 4) + (index + 1) % 4]
        start, end, width = offsets[source], offsets[destination], widths[source]
        assert swapped[end:end + width] == protected[start:start + width]
    assert target['actions']['zero/8'] == target['actions']['off/8']


def paired_metrics(target, limit):
    labeled = [item for item in target['current']['common'] if item['label'] is not None]
    metrics = {}
    for arm, receipt in target['actions'].items():
        trace = receipt['trace']
        success = trace[-1]['reward'] > 0
        metrics[arm] = dict(
            cost=len(trace) if success else limit,
            brier=sum((item['probabilities'][arm] - item['label']) ** 2 for item in labeled) / len(labeled),
            success=int(success),
        )
    return metrics


def audit_gates(effects, age):
    def positive(arm, metric, threshold):
        effect = effects[arm][metric]
        return effect['gain'] >= threshold and effect['ci95'][0] > 0

    def lower(arm, metric='cost'):
        return effects[arm][metric]['ci95'][0]

    controls = ('off/8', 'swapped/8', 'scrambled/8')
    return dict(
        history_action=all(positive(arm, 'cost', 2) and lower(arm, 'success') >= -.05 for arm in controls),
        probability=all(positive(arm, 'brier', .005) for arm in controls),
        exact_noninferior=all(lower(arm) >= -2 for arm in ('literal/fixed', 'literal/role')),
        **({'early_capacity': all(positive(arm, 'cost', 2) for arm in ('uniform/8', 'partition/8'))
            and lower('one/8') >= -2} if age == 'earlier' else {'late_noninferior': lower('uniform/8') >= -2}),
    )


def check(data, protocol, limit):
    reported = read(data / 'verified.json')
    groups = defaultdict(list)
    counts = dict(exposure=0, common=0, actual=0, sealed=sum(1 for _ in rows(data / 'sealed.jsonl.gz')))
    layout_ids = set()
    for row in rows(data / 'worlds.jsonl.gz'):
        layout = row['side'], row['index']
        assert layout not in layout_ids
        layout_ids.add(layout)
        counts['exposure'] += sum(len(receipt['trace']) for receipt in row['exposures'])
        for age, target in row['targets'].items():
            check_payloads(row['cues'], target)
            groups[row['side'], age].append(paired_metrics(target, limit))
            counts['common'] += len(target['current']['trace'])
            counts['actual'] += sum(len(receipt['trace']) for receipt in target['actions'].values())
    assert counts == reported['counts']
    results = {}
    for (side, age), blocks in groups.items():
        key = f'{side}/{age}'
        n = len(blocks)
        assert n == protocol['blocks_per_side'] == reported['groups'][key]['blocks']
        draws = np.random.default_rng(protocol['bootstrap_seed'] + (side == 'north')).integers(
            n, size=(protocol['bootstrap_draws'], n))
        weights = np.array([np.bincount(sample, minlength=n) for sample in draws]) / n
        official = reported['groups'][key]['effects']
        effects = {}
        for arm, arm_metrics in official.items():
            effects[arm] = {}
            for metric, record in arm_metrics.items():
                delta = np.array([block[arm][metric] - block['protected/8'][metric] for block in blocks])
                if metric == 'success':
                    delta = -delta
                band = np.quantile(weights @ delta, (.025, .975)).tolist()
                gain = float(delta.mean())
                assert np.allclose([gain, *band], [record['gain'], *record['ci95']], atol=1e-12, rtol=0)
                effects[arm][metric] = dict(gain=gain, ci95=band)
        gates = {name: 'PASS' if value else 'FAIL' for name, value in audit_gates(effects, age).items()}
        assert gates == reported['groups'][key]['gates']
        results[key] = dict(gates=gates, blocks=n, paired_effects_checked=sum(map(len, effects.values())))
    assert set(results) == set(reported['groups'])
    return dict(status=reported['status'], layouts=sum(item['blocks'] for item in results.values()),
                counts=counts, groups=results, history_bytes=49)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('protocol_dir', type=Path)
    args = parser.parse_args()
    protocol = read(args.protocol_dir / 'NI2-Context-Rebalance-v1.json')
    limit = read(args.protocol_dir / 'NI2-Memory-Gym-Path.json')['max_steps']
    print(json.dumps(check(args.data, protocol, limit), indent=2, sort_keys=True))
