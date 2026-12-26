"""Recount terminal criteria and replay selected original Gymnasium trajectories."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import pi, remainder
from pathlib import Path
import sys

import numpy as np


TARGETS = (-0.60, 0.0, 0.60)


def rows(path):
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)


def coordinate(record):
    return record['family'], record['pair'], record['twin']


def terminal_success(goal, endpoint):
    angle, speed = endpoint
    return abs(remainder(angle - TARGETS[goal], 2 * pi)) <= 0.30 and abs(speed) <= 0.85


def replay(world, plan):
    from gymnasium.envs.classic_control.pendulum import PendulumEnv

    assert world[0] == 0 and len(plan) == 8
    env = PendulumEnv(g=world[3] * 2 / 3)
    trace = []
    try:
        env.m = 6.0 / world[4]
        env.state = np.array(world[1:3], dtype=np.float64)
        for value in plan:
            torque = np.array([value * env.max_torque], dtype=np.float32)
            for _ in range(6):
                env.step(torque)
                trace.append((float(torque[0]), tuple(map(float, env.state))))
        fingerprint = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(',', ':'),
                                                  allow_nan=False).encode()).hexdigest()
        return tuple(map(float, env.state)), fingerprint
    finally:
        env.close()


def audit(root):
    worlds = {coordinate(row): row for row in rows(root / 'public-inputs.jsonl.gz')}
    native = {}
    for row in rows(root / 'native-actions.jsonl.gz'):
        key = coordinate(row), tuple(row['plan'])
        assert key not in native and row['steps'] == 48 and worlds[key[0]]['goal'] == row['goal']
        native[key] = row
    totals = defaultdict(Counter)
    matched = {}
    checked = set()
    disagreements = 0
    records = 0
    for row in rows(root / 'forecasts.jsonl.gz'):
        case = coordinate(row)
        panel = totals[case[0], row['mode']]
        panel['total'] += 1
        records += 1
        chart = row['forecast']
        disagreements += chart['eight'] != chart['unfold']
        pair = case, row['replica']
        if pair in matched:
            assert matched.pop(pair) == chart
        else:
            matched[pair] = chart
        for name, plan in chart.items():
            key = case, tuple(plan)
            observation = native[key]
            panel[name] += terminal_success(row['goal'], observation['endpoint'])
            if (case[1:] == (0, 0) and row['mode'] == 'ask' and row['replica'] == 117
                    and name in ('eight', 'four', 'cem', 'guided-fixed') and key not in checked):
                endpoint, identity = replay(worlds[case]['world'], plan)
                assert endpoint == tuple(observation['endpoint']) and identity == observation['trace_sha256']
                checked.add(key)
    official = json.loads((root / 'verified.json').read_text())
    assert not matched and checked and len(worlds) == official['worlds']
    assert records == official['forecasts'] and disagreements == official['unfold_action_mismatches'] == 0
    steps = sum(row['steps'] for row in native.values())
    assert (len(native), steps) == (official['actual_unique_rollouts'], official['actual_native_steps'])
    panels = {}
    for pair, scores in sorted(totals.items()):
        label = '/'.join(pair)
        count = scores.pop('total')
        rates = {name: hits / count for name, hits in sorted(scores.items())}
        for name, rate in rates.items():
            assert abs(official['panels'][label]['metrics'][name][0] - rate) < 1e-12
        panels[label] = dict(samples=count, rates=rates, gates=official['panels'][label]['gates'])
    return dict(worlds=len(worlds), forecasts=records, native_unique=len(native), native_steps=steps,
                direct_replays=len(checked), explicit_unfold_disagreements=disagreements,
                ask_idle_plans_match=True, panels=panels, strict=official['status'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('gym_site', type=Path)
    args = parser.parse_args()
    sys.path.append(str(args.gym_site.resolve()))
    print(json.dumps(audit(args.result), indent=2, sort_keys=True))
