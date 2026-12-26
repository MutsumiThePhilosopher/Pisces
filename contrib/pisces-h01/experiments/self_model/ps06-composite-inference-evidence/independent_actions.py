"""Replay deterministic movement and compute holdout effects from frozen data."""
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np


MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))
WORLD = ('family', 'pair', 'twin')
COMPARISONS = ('four', 'restart', 'direct', 'unfold', 'swap', 'clear', 'freeze')


def rows(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


def key(row, fields):
    return tuple(row[field] for field in fields)


def replay(row):
    board = row['board']
    width = len(board[0])
    position, = ((x, y) for x, line in enumerate(board) for y, cell in enumerate(line) if cell == 'S')
    path = [position[0] * width + position[1]]
    for step, action in enumerate(row['actions'], start=1):
        dx, dy = MOVES[action]
        position = (max(0, min(len(board) - 1, position[0] + dx)),
                    max(0, min(width - 1, position[1] + dy)))
        x, y = position
        assert board[x][y] not in 'GH' or (step == len(row['actions']) and board[x][y] == 'G')
        path.append(x * width + y)
    assert board[position[0]][position[1]] == 'G' and path[-1] == row['final']
    assert len(path) == row['steps'] + 1
    assert sha256(json.dumps(path, separators=(',', ':')).encode()).hexdigest() == row['fingerprint']
    return path[-1]


def audit(directory, protocol):
    expected = json.loads((directory / 'verified.json').read_text())
    actions = rows(directory / 'native-actions.jsonl.gz')
    forecasts = rows(directory / 'forecasts.jsonl.gz')
    labels = {key(row, (*WORLD, 'phase')): row['label'] for row in rows(directory / 'labels.jsonl.gz')}
    terminal = {key(row, (*WORLD, 'choice')): replay(row) for row in actions}
    assert len(terminal) == len(actions) == expected['native_trajectories'] == 800
    assert len(forecasts) == expected['forecasts'] == 1920
    assert sum(row['steps'] for row in actions) == expected['native_steps'] == 4505
    consumed = set()
    samples = defaultdict(lambda: defaultdict(list))
    for row in forecasts:
        world = key(row, WORLD)
        family, pair, twin = world
        phase = row['phase']
        label = labels[(*world, phase)]
        probabilities = row['probabilities']
        assert probabilities['iterate'] == probabilities['unfold']
        true_cell = terminal.get((*world, label))
        for arm, distribution in probabilities.items():
            choice = max(range(len(distribution)), key=distribution.__getitem__)
            result = (*world, choice)
            consumed.add(result)
            brier = sum((mass - (index == label)) ** 2 for index, mass in enumerate(distribution))
            samples[(f'{family}/{phase}', arm)][pair].append((terminal[result] == true_cell, brier, twin, row['seed']))
    assert consumed == set(terminal)
    n = protocol['pairs_per_family']
    bootstrap = np.random.default_rng(protocol['bootstrap_seed']).integers(n, size=(protocol['bootstrap_draws'], n))
    result = {}
    for panel, official in expected['panels'].items():
        rates = {}
        for arm, metrics in official['metrics'].items():
            groups = samples[panel, arm]
            assert set(groups) == set(range(n))
            paired = []
            for index in range(n):
                group = groups[index]
                assert {(row[2], row[3]) for row in group} == {(twin, seed) for twin in (0, 1) for seed in protocol['replicas']}
                paired.append(np.mean([row[:2] for row in group], axis=0))
            rates[arm] = np.array(paired)
            assert isclose(rates[arm][:, 0].mean(), metrics['success'], abs_tol=1e-12)
            assert isclose(rates[arm][:, 1].mean(), metrics['brier'], abs_tol=1e-12)
        result[panel] = {}
        for arm in COMPARISONS:
            delta = rates['iterate'] - rates[arm]
            for axis, name, multiplier in ((0, 'gain', 1), (1, 'brier_improvement', -1)):
                difference = multiplier * delta[:, axis]
                value = [float(difference.mean()), *map(float, np.quantile(difference[bootstrap].mean(axis=1), [.025, .975]))]
                assert np.allclose(value, official['effects'][arm][name], atol=1e-12, rtol=0)
                if name == 'gain':
                    result[panel][arm] = official['effects'][arm][name]
    return dict(distinct_simulated_routes=len(actions), steps=expected['native_steps'], identical_unfold=len(forecasts),
                gates={name: {arm: panel['effects'][arm]['status'] for arm in COMPARISONS}
                       for name, panel in expected['panels'].items()}, gains=result, strict=expected['strict'])


if __name__ == '__main__':
    output, config = map(Path, sys.argv[1:])
    print(json.dumps(audit(output, json.loads(config.read_text())), indent=2, sort_keys=True))
