"""Recount terminal effects and replay fixed witnesses from the locked simulations."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from math import isclose
from pathlib import Path
import sys

from independent_endpoints import coordinate, replay, rows, terminal_success


EXCHANGE = ('own', 'proposal', 'trajectory', 'proposal-trajectory', 'error', 'proposal-error', 'trajectory-error', 'all')
FACTOR_NAMES = ('proposal', 'trajectory', 'error')
PORTFOLIO = ('adaptive-share', 'adaptive-private', 'alternate-share', 'alternate-private')


def effects(rates, study):
    if study == 'portfolio':
        adaptive_shared, adaptive_private, alternating_shared, alternating_private = (rates[a] for a in PORTFOLIO)
        return dict(routing=(adaptive_shared + adaptive_private - alternating_shared - alternating_private) / 2,
                    sharing=(adaptive_shared + alternating_shared - adaptive_private - alternating_private) / 2,
                    interaction=adaptive_shared - adaptive_private - alternating_shared + alternating_private)
    factorial = {}
    for idx, name in enumerate(FACTOR_NAMES):
        factorial[name] = sum((1 - 2 * ((mask >> idx) & 1)) * rates[arm]
                              for mask, arm in enumerate(EXCHANGE)) / 4
    for left, right in combinations(range(3), 2):
        name = f'{FACTOR_NAMES[left]}-{FACTOR_NAMES[right]}'
        factorial[name] = sum((1 - 2 * ((mask >> left) & 1)) * (1 - 2 * ((mask >> right) & 1)) * rates[arm]
                              for mask, arm in enumerate(EXCHANGE)) / 2
    return factorial


def audit(root, study):
    exchange = study == 'exchange'
    reference = 'own' if exchange else 'adaptive-share'
    plan_key, seed_key = ('forecast', 'replica') if exchange else ('plans', 'seed')
    official = json.loads((root / 'verified.json').read_text())
    worlds = {coordinate(row): row for row in rows(root / 'public-inputs.jsonl.gz')}
    execution = {}
    for row in rows(root / 'native-actions.jsonl.gz'):
        key = coordinate(row), tuple(row['plan'])
        assert key not in execution and row['steps'] == 48 and row['goal'] == worlds[key[0]]['goal']
        execution[key] = row
    groups, strata = defaultdict(Counter), defaultdict(Counter)
    pending_modes, visited, direct_witnesses = {}, set(), set()
    scored = 0
    unfolded = 0
    witnesses = {reference, 'four', 'proposal-trajectory', 'all'} if exchange else {*PORTFOLIO, 'swap', 'clear'}
    for row in rows(root / 'forecasts.jsonl.gz'):
        case = coordinate(row)
        family, pair, twin = case
        mode, seed = row['mode'], row[seed_key]
        pair_key = case, seed
        assert (pair_key, mode) not in visited
        visited.add((pair_key, mode))
        plans = row[plan_key]
        if pair_key in pending_modes:
            assert pending_modes.pop(pair_key) == plans
        else:
            pending_modes[pair_key] = plans
        unfolded += plans[reference] != plans['unfold']
        group = groups[family, mode]
        group['rows'] += 1
        subgroup = strata[family, mode, worlds[case].get('matching')]
        subgroup['rows'] += 1
        for name, plan in plans.items():
            key = case, tuple(plan)
            run = execution[key]
            success = terminal_success(run['goal'], run['endpoint'])
            group[name] += success
            subgroup[name] += success
            scored += 1
            if pair < 2 and twin == 0 and seed == 117 and mode == 'ask' and name in witnesses and key not in direct_witnesses:
                endpoint, fingerprint = replay(worlds[case]['world'], plan)
                assert endpoint == tuple(run['endpoint']) and fingerprint == run['trace_sha256']
                direct_witnesses.add(key)
    assert not pending_modes and direct_witnesses and unfolded == 0
    assert len(visited) == official['forecasts' if exchange else 'rows'] and len(worlds) == official['worlds']
    if not exchange:
        assert scored == official['scored_plans']
    steps = sum(row['steps'] for row in execution.values())
    assert len(execution) == official['actual_unique_rollouts'] and steps == official['actual_native_steps']
    panels = {}
    for (family, mode), totals in sorted(groups.items()):
        label = f'{family}/{mode}'
        rates = {name: hits / totals['rows'] for name, hits in sorted(totals.items()) if name != 'rows'}
        panel = official['panels'][label]
        factorial = effects(rates, study)
        for name, value in rates.items():
            expected = panel['metrics'][name][0] if exchange else panel['metrics'][name]['success']
            assert isclose(value, expected, abs_tol=1e-12)
        for name, value in factorial.items():
            assert isclose(value, panel['factor_effects' if exchange else 'factorial'][name][0], abs_tol=1e-12)
        result = dict(rates=rates, factorial_means=factorial, panel_rows=totals['rows'])
        if exchange:
            matching_losses = {}
            for match in ('nearby', 'reflected'):
                tally = strata[family, mode, match]
                loss = (tally['own'] - tally['all']) / tally['rows']
                assert isclose(loss, panel['by_matching'][match]['own_minus']['all']['behavior'][0], abs_tol=1e-12)
                matching_losses[match] = loss
            result['matching_all_losses'] = matching_losses
        panels[label] = result
    return dict(study=study, strict=official['status' if exchange else 'strict'], worlds=len(worlds),
                forecasts=len(visited), scored_plans=scored, native_unique=len(execution), native_steps=steps,
                witness_replays=len(direct_witnesses), ask_idle_plans_match=True, unfold_disagreements=unfolded,
                panels=panels)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('gym_site', type=Path)
    parser.add_argument('study', choices=('exchange', 'portfolio'))
    args = parser.parse_args()
    sys.path.append(str(args.gym_site.resolve()))
    print(json.dumps(audit(args.result, args.study), indent=2, sort_keys=True))
