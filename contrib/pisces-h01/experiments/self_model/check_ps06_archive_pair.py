"""Independently reconstruct endpoint and paired contrast scores from native PS-06 receipts."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)


def endpoint(family, aim, point):
    dx, dv = point[0] - aim[0], point[1] - aim[1]
    if family == 'pendulum':
        dx = math.remainder(dx, 2 * math.pi)
        tolerance = (.30, .85)
    else:
        assert family == 'mountain-car'
        tolerance = (.065, .012)
    error = max(abs(dx) / tolerance[0], abs(dv) / tolerance[1])
    return float(error <= 1), error


def interval(values, weights, lo=.025, hi=.975):
    means = weights @ values / len(values)
    return [float(values.mean()), *np.quantile(means, (lo, hi)).tolist()]


def compare(panel, samples, protocol, ref):
    arms = list(panel['rates'])
    count = len(samples)
    keys = {(twin, replica, goal) for twin in (0, 1) for replica in protocol['replicas'] for goal in (0, 1)}
    assert all(set(cases) == keys for cases in samples.values())
    # One mean per matched initial-state pair, retaining all nested replicates.
    block = {arm: np.array([np.mean([cell[arm] for cell in samples[i].values()], axis=0)
                           for i in range(count)]) for arm in arms}
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    picks = rng.integers(count, size=(protocol['bootstrap_draws'], count))
    weights = np.array([np.bincount(pick, minlength=count) for pick in picks])
    for arm, values in block.items():
        assert abs(values[:, 0].mean() - panel['rates'][arm]) < 1e-12
        if arm == ref:
            continue
        success = block[ref][:, 0] - values[:, 0]
        loss = values[:, 1] - block[ref][:, 1]
        entry = panel['effects'][arm]
        assert np.allclose(interval(success, weights), entry['success'], atol=1e-12, rtol=0)
        assert np.allclose(interval(loss, weights), entry.get('endpoint_error', entry.get('endpoint')), atol=1e-12, rtol=0)
    if 'factorial' not in panel:
        return None
    contrasts = {
        'broad-prefix-refresh': [('broad-refresh', 'local-refresh')],
        'broad-prefix-frozen': [('broad-frozen', 'local-frozen')],
        'refresh-after-broad': [('broad-refresh', 'broad-frozen')],
        'refresh-after-local': [('local-refresh', 'local-frozen')],
        'interaction': [('broad-refresh', 'broad-frozen'), ('local-frozen', 'local-refresh')],
        'broad-prefix-midpoint': [('three', 'local-three')],
    }
    for contrast, terms in contrasts.items():
        delta = sum(block[plus][:, 0] - block[minus][:, 0] for plus, minus in terms)
        expected = panel['factorial'][contrast]
        assert np.allclose(interval(delta, weights), expected['success'], atol=1e-12, rtol=0)
        if expected['simultaneous'] is not None:
            assert np.allclose(interval(delta, weights, .00625, .99375)[1:], expected['simultaneous'], atol=1e-12, rtol=0)
    return panel['factorial']['refresh-after-broad']


def audit(root, protocol):
    report = read(root / 'verified.json')
    budget = read(root / 'budget-audit.json')
    native, steps = {}, 0
    for row in rows(root / 'native-actions.jsonl.gz'):
        key = row['family'], row['pair'], row['twin'], tuple(row['plan'])
        assert key not in native and len(row['trace_sha256']) == 64
        assert row['steps'] == (48 if row['family'] == 'pendulum' else 72)
        native[key] = row['endpoint']
        steps += row['steps']
    assert len(native) == report['native_trajectories'] and steps == report['native_steps']
    ref = 'broad-refresh' if 'exact_mismatches' in report else 'iterate'
    groups = defaultdict(lambda: defaultdict(dict))
    exact_changes, used = 0, set()
    for row in rows(root / 'predictions.jsonl.gz'):
        family = row['family']
        panel = groups[f"{family}/{row['mode']}"][row['pair']]
        key = row['twin'], row['replica'], row['goal']
        assert key not in panel
        assert row['plans'][ref] == row['plans']['unfold']
        exact_changes += 1
        panel[key] = {}
        for arm, plan in row['plans'].items():
            native_key = family, row['pair'], row['twin'], tuple(plan)
            used.add(native_key)
            panel[key][arm] = endpoint(family, row['q'], native[native_key])
    assert used == native.keys() and exact_changes == report['forecasts']
    assert len(groups) == len(report['panels']) and all(len(s) == protocol['pairs_per_family'] for s in groups.values())
    factorial = {name: compare(report['panels'][name], samples, protocol, ref) for name, samples in groups.items()}
    assert all(value == 'FAIL' for value in report['strict_by_mode'].values())
    assert budget.get('read_rollouts', budget.get('late_read_rollouts')) == 0
    closure = report['closed']
    late = closure.get('late_goals', closure.get('late_binding'))
    assert len(late) == 2 and all(row.get('changed_action', row.get('different_action')) for row in late.values())
    return dict(trajectories=len(native), steps=steps, exact_actions_checked=exact_changes,
                late_read_rollouts=0, strict=report['strict'], panels=report['strict_by_mode'],
                broad_refresh_effects={key: value for key, value in factorial.items() if value is not None})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('protocol', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.results, read(args.protocol)), indent=2, sort_keys=True))
