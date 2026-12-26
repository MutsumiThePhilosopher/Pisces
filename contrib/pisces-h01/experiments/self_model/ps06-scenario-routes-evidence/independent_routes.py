"""Recompute the fixed-route probability ceiling and native arrival controls."""
from collections import defaultdict
import gzip
from itertools import combinations
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np


GOALS = (24, 19, 23)
SIDE = 5
CONTROLS = ('four', 'uniform', 'fixed', 'one-cut', 'swap', 'clear', 'unfold', 'exact', 'product')


def rows(path):
    with gzip.open(path, 'rt') as stream:
        yield from (json.loads(line) for line in stream)


def routes(target):
    y, x = divmod(target, SIDE)
    ordered = list(combinations(range(x + y), y))
    mask_and_actions = []
    for route in range(16):
        south = set(ordered[route * (len(ordered) - 1) // 15])
        moves = tuple(1 if index in south else 2 for index in range(x + y))
        position = mask = 0
        for action in moves:
            position += SIDE if action == 1 else 1
            mask |= 1 << position
        mask_and_actions.append((mask, moves))
    return mask_and_actions


def check_route(row, actions):
    assert row['frames'] and len(row['frames']) <= len(actions)
    position = 0
    reached = False
    for index, (action, next_pos, reward, terminal, truncated) in enumerate(row['frames']):
        assert action == actions[index] and not truncated
        position += SIDE if action == 1 else 1
        y, x = divmod(position, SIDE)
        tile = row['board'][y][x]
        end = tile in 'HG'
        goal = tile == 'G'
        assert (next_pos, reward, terminal) == (position, float(goal), end)
        assert not end or index + 1 == len(row['frames'])
        reached |= goal
    assert reached == row['reached']
    return int(reached)


def audit(directory, protocol):
    official = json.loads((directory / 'verified.json').read_text())
    bounds = json.loads((directory / 'audit.json').read_text())['expected_arrival_by_topology']
    selected = [routes(goal) for goal in GOALS]
    source = {(row['family'], row['pair'], row['twin']): row for row in rows(directory / 'public-inputs.jsonl.gz')}
    assert len(source) == official['worlds'] == 384
    observed = {}
    steps = 0
    for row in rows(directory / 'native.jsonl.gz'):
        identity = tuple(row[k] for k in ('family', 'pair', 'twin', 'goal', 'action'))
        assert identity not in observed
        observed[identity] = check_route(row, selected[row['goal']][row['action']][1])
        steps += len(row['frames'])
    assert len(observed) == official['routes'] == 4764 and steps == official['native_steps'] == 20438
    seen = set()
    estimates = defaultdict(lambda: defaultdict(list))
    scores = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    phases = {}
    for row in rows(directory / 'forecasts.jsonl.gz'):
        family, pair, twin, goal = identity = tuple(row[key] for key in ('family', 'pair', 'twin', 'goal'))
        packets = row['probabilities']
        assert packets['adaptive'] == packets['unfold']
        tag = row['phase']
        assert (*identity, tag) not in seen
        seen.add((*identity, tag))
        phases[(*identity, tag)] = packets['adaptive']
        world = source[identity[:3]]
        masks, weights = world['masks'], world['mass']
        exact = [sum(weight for hazard, weight in zip(masks, weights, strict=True) if not hazard & mask)
                 for mask, _ in selected[goal]]
        assert np.allclose(exact, packets['exact'][1:], atol=8e-8, rtol=0)
        assert isclose(exact[int(packets['exact'][0])], max(exact), abs_tol=8e-8, rel_tol=0)
        for arm in ('adaptive', *CONTROLS):
            choice = int(packets[arm][0])
            scores[(family, tag)][arm][pair].append(observed[(*identity, choice)])
            if tag == 'ask':
                estimates[family][arm].append(exact[choice])
    assert len(seen) == official['decisions'] == 2304
    assert all(packets == phases[(*key[:4], 'idle' if key[-1] == 'ask' else 'ask')]
               for key, packets in phases.items())
    result = {}
    for f, scores_by_arm in estimates.items():
        exact, product, adaptive = (np.mean(scores_by_arm[arm]) for arm in ('exact', 'product', 'adaptive'))
        assert all(isclose(value, bounds[str(f)][arm], abs_tol=1e-12, rel_tol=0)
                   for arm, value in (('exact', exact), ('product', product), ('adaptive', adaptive)))
        result[protocol['families'][f]] = dict(exact_over_product=float(exact - product),
                                               exact_over_adaptive=float(exact - adaptive), phases={})
    for (f, phase), panel in scores.items():
        family = protocol['families'][f]
        expected = official['panels'][f'{family}/{phase}']
        count = len(panel['adaptive'])
        rng = np.random.default_rng(protocol['bootstrap_seed'])
        draws = rng.integers(count, size=(protocol['bootstrap_draws'], count))
        means = {}
        for arm, per_pair in panel.items():
            assert set(per_pair) == set(range(count)) and all(len(data) == 6 for data in per_pair.values())
            means[arm] = np.asarray([np.mean(per_pair[index]) for index in range(count)])
            assert isclose(means[arm].mean(), expected['metrics'][arm]['arrival'], abs_tol=1e-12)
        for arm in CONTROLS:
            gain = means['adaptive'] - means[arm]
            statistics = [float(gain.mean()), *np.quantile(gain[draws].mean(1), [.025, .975]).tolist()]
            assert np.allclose(statistics, expected['contrasts'][arm]['effects']['arrival'], atol=1e-12, rtol=0)
        result[family]['phases'][phase] = dict(arrival=expected['metrics']['adaptive']['arrival'],
                                              causal=expected['causal'], equal_budget=expected['equal_budget'])
    return dict(topologies=result, physical_routes=len(observed), native_actions=steps, strict=official['strict'])


if __name__ == '__main__':
    folder, plan = map(Path, sys.argv[1:])
    print(json.dumps(audit(folder, json.loads(plan.read_text())), indent=2, sort_keys=True))
