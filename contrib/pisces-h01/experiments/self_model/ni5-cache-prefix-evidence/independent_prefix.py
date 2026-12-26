"""Recompute the prefix-cache resource contrast from parent and cold native rows."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np


OLD_ARMS = ('empty', 'correct', 'zero-guard', 'zero-bytes', 'zero-count', 'zero-scalar', 'zero-priced')


def load(path):
    return json.loads(path.read_text())


def results(path):
    with gzip.open(path, 'rt') as stream:
        rows = [json.loads(line) for line in stream]
    data = {row['key']: row['result'] for row in rows}
    assert len(rows) == len(data)
    return data


def logical(children):
    return [(child['answer'], [row[:3] for row in child['events']]) for child in children]


def cost(sample):
    front = [size for child in sample['children'] for _, size, _, emitted in child['events'] if not emitted]
    warm = [row[1] for row in sample['prewarm']]
    return [sum(front), len(front), sum(front) + sum(warm), len(front) + len(warm)]


def audit(native, ancestor):
    known = results(ancestor / 'executions.jsonl.gz')
    previous = {(world, seed, slot): arms for world, seed, slot, arms in load(ancestor / 'links.json')}
    actual = results(native / 'native.jsonl.gz')
    details = load(native / 'jobs.json')
    catalogs = {world: {item['path']: item['packed_size'] for item in entries}
                for world, entries in load(ancestor / 'catalog.json').items()}
    official = load(native / 'native-verified.json')
    assert set(details) == set(actual) and len(actual) == official['native_waves'] == 120
    assert 3 * len(actual) == official['native_subprocesses'] == 360
    used = set()
    aggregate = defaultdict(lambda: defaultdict(list))
    for world, seed, slot, arms in load(native / 'links.json'):
        old = previous[world, seed, slot]
        empty = known[old['empty']]
        for arm in OLD_ARMS:
            aggregate[world][f'parent-{arm}'].append(cost(known[old[arm]]))
        original = logical(empty['children'])
        for arm, ref in arms.items():
            used.add(ref)
            result = actual[ref]
            children = result['children']
            assert len(children) == result['isolated_children'] == 3
            assert logical(children) == original and result['native_network_blocked'] and not result['prewarm']
            cached = dict(result['cached'])
            assert len(cached) == len(result['cached'])
            assert set(cached) <= {row[0] for row in children[0]['events']}
            assert all(catalogs[world][path] == size for path, size in cached.items())
            charge = sum(((size + 8 + 31) // 32) * 32 for size in cached.values())
            assert charge <= details[ref]['capacity'] == 32768
            assert all(hit == int(index > 0 and path in cached) for index, child in enumerate(children)
                       for path, _, _, hit in child['events'])
            aggregate[world][arm].append(cost(result))
    assert used == set(actual)
    panels = {}
    for world, group in aggregate.items():
        rows = {arm: np.asarray(values) for arm, values in group.items()}
        summed = {arm: values.sum(0) for arm, values in rows.items()}
        match = official['panels'][world]
        assert len(rows['correct']) == match['count'] == 20
        assert {arm: counts.tolist() for arm, counts in summed.items()} == match['metrics']
        empty = summed['parent-empty']
        zero = np.min([counts for arm, counts in summed.items() if arm.startswith('parent-zero')], axis=0)
        correct = summed['correct']
        old_comparison = (zero - correct) / empty
        assert np.allclose(old_comparison, match['vs_parent_zero'], atol=1e-12, rtol=0)
        rng = np.random.default_rng(727131)
        selection = rng.integers(20, size=(4000, 20))
        norms = rows['parent-empty'][selection].sum(1)
        intervals = {}
        for arm in ('zero', 'swap', 'parent-correct'):
            delta = rows[arm] - rows['correct']
            interval = np.vstack((delta.sum(0) / empty,
                                  np.quantile(delta[selection].sum(1) / norms, [.025, .975], axis=0))).T
            assert np.allclose(interval, match['differences'][arm], atol=1e-12, rtol=0)
            intervals[arm] = match['differences'][arm]
        panels[world] = dict(vs_prior_zero=old_comparison.tolist(), differences=intervals)
    return dict(native_waves=len(actual), child_executions=3*len(actual), original_program_results_match=True,
                new_heldout=official['new_heldout_execution'], original_strict=official['prior_strict'], panels=panels)


if __name__ == '__main__':
    native, ancestor = map(Path, sys.argv[1:])
    print(json.dumps(audit(native, ancestor), indent=2, sort_keys=True))
