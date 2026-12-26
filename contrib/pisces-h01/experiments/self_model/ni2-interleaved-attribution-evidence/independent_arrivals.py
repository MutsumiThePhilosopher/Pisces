"""Check aggregate gates from actual synthetic simulator trajectories."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np


CONTRASTS = ('hard', 'pooled', 'literal', 'swapped', 'shuffled', 'zero')


def rows(path):
    with gzip.open(path, 'rt') as source:
        yield from (json.loads(row) for row in source)


def audit(local, config):
    official = json.loads((local / 'verified.json').read_text())
    panels = defaultdict(lambda: defaultdict(dict))
    trajectories = moves = forecasts = 0
    for row in rows(local / 'native.jsonl.gz'):
        family, holes, pair, twin = row['key']
        width = row['width']
        key = f"{config['families'][family]}/{holes}/{width}"
        assert twin not in panels[key][pair]
        frames = row['frames']
        outcomes = []
        for trace in frames:
            assert trace and not any(item[2] or item[3] for item in trace[:-1])
            assert not trace[-1][2] or trace[-1][1] == row['goal']
            outcomes.append(int(bool(trace[-1][2])))
        moves += sum(map(len, frames))
        trajectories += len(frames)
        forecasts += 1
        assigned = set()
        results = defaultdict(list)
        assert set(row['runs']) == {str(seed) for seed in config['seeds']}
        for controller in row['runs'].values():
            for arm, position in controller.items():
                assigned.add(position)
                results[arm].append(outcomes[position])
        assert assigned == set(range(len(frames)))
        assert all(len(results[arm]) == len(config['seeds']) for arm in ('correct', *CONTRASTS))
        panels[key][pair][twin] = {arm: np.mean(values) for arm, values in results.items()}
    assert forecasts == official['stable_forecasts'] == 1280
    assert trajectories == official['unique_trajectories'] == 18510
    assert moves == official['independently_replayed_native_moves'] == 77825
    results = {}
    for key, native in panels.items():
        expected = official['panels'][key]
        n = len(native)
        assert set(native) == set(range(n)) and all(set(pair) == {0, 1} for pair in native.values())
        assert expected['donor_coverage'] == 1.0 and expected['worlds'] == n
        rates = {arm: np.asarray([(native[i][0][arm] + native[i][1][arm]) / 2 for i in range(n)])
                 for arm in ('correct', *CONTRASTS)}
        for arm, values in rates.items():
            assert np.isclose(values.mean(), expected['means'][arm]['arrival'], atol=1e-12, rtol=0)
        rng = np.random.default_rng(config['bootstrap_seed'])
        draws = rng.integers(n, size=(config['bootstrap_draws'], n))
        contrasts = {}
        for arm in CONTRASTS:
            delta = rates['correct'] - rates[arm]
            interval = [float(delta.mean()), *np.quantile(delta[draws].mean(1), [.025, .975]).tolist()]
            assert np.allclose(interval, expected['comparisons'][arm]['arrival'], atol=1e-12, rtol=0)
            point, lower, _ = interval
            passed = lower > -config['noninferior_margin'] if arm == 'literal' else (
                lower > 0 and point >= config['minimum_gain'])
            label = 'PASS' if passed else 'FAIL'
            assert label == expected['gates'][arm]
            contrasts[arm] = {'interval': expected['comparisons'][arm]['arrival'], 'status': label}
        results[key] = dict(arrival=expected['means']['correct']['arrival'], contrasts=contrasts)
    return dict(panels=results, moves=moves, forecasts=forecasts, trajectories=trajectories,
                original=official['original_native_and_PA'], strict=official['strict'])


if __name__ == '__main__':
    local, config = map(Path, sys.argv[1:])
    print(json.dumps(audit(local, json.loads(config.read_text())), sort_keys=True, indent=2))
