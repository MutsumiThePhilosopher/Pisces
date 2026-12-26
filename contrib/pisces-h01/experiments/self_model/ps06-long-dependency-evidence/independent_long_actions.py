"""Recompute matched causal and budget controls from locked choices and routes."""
from collections import defaultdict
import json
from math import log
from pathlib import Path
import sys

import numpy as np

from independent_actions import key, replay, rows, WORLD


def audit(directory, protocol):
    expected = json.loads((directory / 'verified.json').read_text())
    actions = rows(directory / 'native-actions.jsonl.gz')
    forecasts = rows(directory / 'forecasts.jsonl.gz')
    labels = {key(row, (*WORLD, 'scope')): row['label'] for row in rows(directory / 'labels.jsonl.gz')}
    terminal = {key(row, (*WORLD, 'choice')): replay(row) for row in actions}
    assert len(terminal) == len(actions) == expected['native_trajectories'] == 978
    assert len(forecasts) == expected['forecasts'] == 2048
    assert sum(row['steps'] for row in actions) == expected['native_steps'] == 5359
    samples = defaultdict(dict)
    consumed = set()
    for row in forecasts:
        world = key(row, WORLD)
        family, pair, twin = world
        phase, scope = key(row, ('phase', 'scope'))
        label = labels[(*world, scope)]
        true_cell = terminal.get((*world, label))
        probs = row['probabilities']
        assert probs['iterate'] == probs['unfold']
        for arm, (p0, p1) in probs.items():
            where = (*world, int(p1 > p0))
            consumed.add(where)
            group = samples[(f"{protocol['families'][family]}/{phase}/{scope}", arm)]
            assert (pair, twin) not in group
            group[pair, twin] = (terminal[where] == true_cell, (p1 - label) ** 2, -log(max((p0, p1)[label], 1e-8)))
    assert consumed == set(terminal)
    n = protocol['pairs_per_family']
    bootstrap = np.random.default_rng(protocol['bootstrap_seed']).integers(n, size=(protocol['bootstrap_draws'], n))
    result = {}
    for panel, original in expected['panels'].items():
        means = {}
        for arm, scores in original['metrics'].items():
            group = samples[panel, arm]
            assert set(group) == {(pair, twin) for pair in range(n) for twin in (0, 1)}
            values = np.array([[group[pair, 0], group[pair, 1]] for pair in range(n)]).mean(axis=1)
            means[arm] = values
            assert np.allclose(values.mean(0), [scores[name] for name in ('arrival', 'brier', 'log_loss')], atol=1e-12, rtol=0)
        result[panel] = {}
        for arm, effect in original['effects'].items():
            diff = (means['iterate'] - means[arm]) * [1, -1, -1]
            intervals = np.vstack((diff.mean(0), np.quantile(diff[bootstrap].mean(axis=1), [.025, .975], axis=0)))
            for axis, field in enumerate(('action_improvement', 'brier_improvement', 'log_improvement')):
                assert np.allclose(intervals[:, axis], effect[field], atol=1e-12, rtol=0)
            result[panel][arm] = dict(action=effect['action_improvement'], gate=effect['status'])
    return dict(native_routes=len(terminal), simulated_steps=expected['native_steps'], forecasts=len(forecasts),
                original_g4_g5=expected['original_G4_G5'], strict=expected['strict'], panels=result)


if __name__ == '__main__':
    evidence, config = map(Path, sys.argv[1:])
    print(json.dumps(audit(evidence, json.loads(config.read_text())), sort_keys=True, indent=2))
