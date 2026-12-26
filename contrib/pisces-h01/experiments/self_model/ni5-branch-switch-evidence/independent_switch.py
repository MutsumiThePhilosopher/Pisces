"""Recompute the four physical read costs and the precommitted feedback gates."""
from collections import defaultdict
from copy import deepcopy
from functools import lru_cache
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

from independent import raw, read, signature
from independent_routes import branch_for, sha
from ni5_branch_switch import jobs
from verify_ni5_packed_native_import import source_identity

READ_AXES = ('foreground_bytes', 'foreground_reads', 'combined_bytes', 'combined_reads')
METRICS = (*READ_AXES, 'terminal_bytes', 'terminal_reads', 'added_bytes', 'added_reads')
STATIC_ZEROS = ('zero-guard', 'zero-bytes', 'zero-count', 'zero-scalar', 'zero-priced')
SWITCH_ZEROS = ('zero-switch', 'zero-switch-count', 'zero-switch-bytes')
identify = lru_cache(maxsize=None)(source_identity)


def resident(stage, before, wanted, plan, world):
    retained = set(wanted) & before.keys()
    assert stage['evict'] == sorted(before.keys() - retained), 'cache eviction differs'
    missing = [path for path in wanted if path not in retained]
    assert [r[0] for r in stage['reads']] == missing, 'native phase charged different source reads'
    result = {k: before[k] for k in retained}
    for path, size, digest, packed in stage['reads']:
        assert (size, digest, packed) == identify(world, path), 'prefetch source identity differs'
        result[path] = packed
    quantum, overhead = plan['quantum'], plan['index_bytes']
    used = sum((size + overhead + quantum - 1) // quantum * quantum for size in result.values())
    assert stage['allocated'] == used <= plan['capacity'] and stage['packed'] == sum(result.values())
    return result


def tally(record, plan, world):
    assert record['native_network_blocked'] and len(record['children']) == 3
    first, second, _ = plan['requests']
    assert first[0] == second[0] and first[1] % 2 == 0 and second[1] == first[1] + 1
    answers = [x['answer'] for x in record['children']]
    assert len(answers[0]) == 4 and answers[0][0] == answers[1][0]
    routes = [branch_for(answer[0], request[1] % 2) for answer, request in zip(answers, plan['requests'], strict=True)]
    assert routes[0] != routes[1] and record['signal'] == routes[0] and routes == [r[1] for r in answers], 'wrong feedback bit'
    before = resident(record['initial'], {}, plan['initial'], plan, world)
    after = resident(record['switched'], before, plan['menus'][routes[0]], plan, world)
    prewarm = [r[1] for r in record['initial']['reads']]
    refill = [r[1] for r in record['switched']['reads']]
    demand, later = [], []
    for index, (cache, child) in enumerate(zip((before, after, after), record['children'], strict=True)):
        seen = set()
        for path, size, digest, hit in child['events']:
            assert path not in seen and (size, digest) == identify(world, path)[:2]
            assert hit == int(path in cache), 'wrong physical hit'
            seen.add(path)
            if not hit:
                demand.append(size)
                if index:
                    later.append(size)
    physical = demand + prewarm + refill
    return np.array((sum(demand), len(demand), sum(physical), len(physical), sum(later), len(later),
                     sum(refill), len(refill)), dtype=np.int64)


def check_altered(record, plan, world):
    switch = deepcopy(record)
    switch['signal'] ^= 1
    hit = deepcopy(record)
    next(event for c in hit['children'] for event in c['events'])[3] ^= 1
    refill = deepcopy(record)
    refill['switched']['reads'].pop()
    rejected = []
    for name, sample in (('signal', switch), ('hit', hit), ('unbilled_refill', refill)):
        try:
            tally(sample, plan, world)
        except AssertionError:
            rejected.append(name)
        else:
            raise AssertionError(f'malformed {name} accepted')
    return rejected


def bootstrap(group_changes, empty, weights):
    seed_gains = group_changes.sum(axis=0) / empty.sum()
    by_group = group_changes.mean(axis=1)
    draws = (weights @ by_group) / (weights @ empty).clip(min=1)
    a, b = np.quantile(draws, (.025, .975))
    return dict(gain=float(seed_gains.mean()), lower=float(a), upper=float(b), seed_gains=seed_gains.tolist())


def strong(value, threshold):
    return value['gain'] >= threshold and value['lower'] > 0 and min(value['seed_gains']) > 0


def equivalent(a, b):
    return np.allclose([a['gain'], a['lower'], a['upper'], *a['seed_gains']],
                       [b['gain'], b['lower'], b['upper'], *b['seed_gains']], rtol=0, atol=1e-12)


def verify(out, cond, parent, archive):
    mark, begin, end = (read(out / name) for name in ('menu-lock.json', 'settlement-open.json', 'settlement-lock.json'))
    assert mark['locked_ns'] < begin['opened_ns'] < end['closed_ns']
    assert begin['lock'] == sha(out / 'menu-lock.json') and mark['menus'] == sha(out / 'menus.jsonl.gz')
    assert mark['freeze'] == sha(out / 'freeze.json')
    assert all(sha(out / f) == digest for f, digest in end['files'].items())
    cfg, queue, links = jobs(out, cond, parent, archive)
    receipts = raw(out / 'native.jsonl.gz')
    official = read(out / 'verified.json')
    assert links == read(out / 'links.json') and len(links) == 120
    assert receipts.keys() == queue.keys() and len(receipts) == end['count'] == 740
    physical = {}
    world_for = {'purelib': 'packages', 'stdlib': 'stdlib'}
    for key, plan in queue.items():
        physical[key] = tally(receipts[key], plan, world_for[plan['root_kind']])
    grouped = defaultdict(dict)
    changes = defaultdict(int)
    zeros_with_changes = defaultdict(int)
    for row in links:
        world, variant = row['world'], row['jobs']
        key = row['case'], row['seed']
        assert key not in grouped[world]
        baseline = signature(receipts[variant['empty']])
        grouped[world][key] = {arm: physical[tag] for arm, tag in variant.items()}
        assert all(signature(receipts[tag]) == baseline for tag in variant.values())
        correct = queue[variant['correct']]
        blind = queue[variant['blind']]
        static = queue[variant['static']]
        assert correct['initial'] == blind['initial'] == static['initial']
        assert blind['menus'][0] == blind['menus'][1] and static['menus'] == [static['initial']] * 2
        changes[world] += correct['menus'][0] != correct['menus'][1]
        for treatment, source in zip(SWITCH_ZEROS, ('zero-guard', 'zero-count', 'zero-bytes'), strict=True):
            candidate = queue[variant[treatment]]
            assert candidate['initial'] == queue[variant[source]]['initial']
            assert receipts[variant[treatment]]['signal'] == receipts[variant['correct']]['signal']
        zero = queue[variant['zero-switch']]
        zeros_with_changes[world] += zero['menus'][0] != zero['menus'][1]
    summary = {}
    for world, cases in grouped.items():
        seeds = cfg['seeds']
        groups = sorted({g for g, _ in cases})
        assert len(groups) == 20 and len(cases) == 60
        arms = next(iter(cases.values())).keys()
        data = {arm: np.array([[cases[g,s][arm] for s in seeds] for g in groups]) for arm in arms}
        assert np.all(data['empty'] == data['empty'][:, 0:1, :])
        rng = np.random.default_rng(cfg['bootstrap_seed'])
        picked = rng.integers(len(groups), size=(cfg['bootstrap_draws'], len(groups)))
        count = np.array([np.bincount(draw, minlength=len(groups)) for draw in picked])
        expected = official['panels'][world]
        assert expected['signal_changes_menu'] == changes[world]
        effects = {axis: {} for axis in READ_AXES}
        for arm, rows in data.items():
            mean = dict(zip(METRICS, rows.mean(axis=(0,1)), strict=True))
            assert all(isclose(value, expected['mean'][arm][name], abs_tol=1e-9) for name, value in mean.items())
            if arm == 'correct':
                continue
            for col, axis in enumerate(READ_AXES):
                diff = rows[:, :, col] - data['correct'][:, :, col]
                effect = bootstrap(diff, data['empty'][:, 0, col % 2], count)
                assert equivalent(effect, expected['effects'][axis][arm])
                effects[axis][arm] = effect
        margin = cfg['noninferior_margin']
        threshold = cfg['minimum_gain']
        strict = {}
        for axis in READ_AXES[:2]:
            for arm in (*STATIC_ZEROS, *SWITCH_ZEROS, 'swap', 'shuffle'):
                strict[f'{axis}/{arm}'] = 'PASS' if strong(effects[axis][arm], threshold) else 'FAIL'
            strict[f'{axis}/literal'] = 'PASS' if effects[axis]['literal']['lower'] > -margin else 'FAIL'
        engineering = {}
        for arm in ('static', 'blind'):
            axes = [effects[axis][arm] for axis in READ_AXES]
            passed = any(strong(a, 0) for a in axes[:2]) and all(a['lower'] > -margin for a in axes)
            engineering[arm] = 'PASS' if passed else 'FAIL'
        assert expected['engineering'] == engineering and expected['strict'] == strict
        summary[world] = dict(menu_changes=changes[world], zero_menu_changes=zeros_with_changes[world],
                              engineering=engineering, strict='PASS' if all(v=='PASS' for v in strict.values()) else 'FAIL',
                              correct_refill={m: expected['mean']['correct'][m] for m in ('added_reads','added_bytes')},
                              static={axis: effects[axis]['static']['gain'] for axis in READ_AXES},
                              zero_count={axis: effects[axis]['zero-switch-count']['gain'] for axis in READ_AXES})
    tag = next(row['jobs']['correct'] for row in links if row['world'] == 'packages'
               and receipts[row['jobs']['correct']]['switched']['reads'])
    negatives = check_altered(receipts[tag], queue[tag], 'packages')
    return dict(waves=len(receipts), native_children=3*len(receipts), windows=len(links),
                worlds=summary, rejected_controls=negatives, forecasts_before_execution=True)


if __name__ == '__main__':
    print(json.dumps(verify(*(Path(a) for a in sys.argv[1:])), indent=2, sort_keys=True))
