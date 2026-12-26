"""Audit the locked, paired native branches and two-axis upper bounds."""
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

from independent import cost, exact_saved, raw, read, signature
from ni5_conditional_demand import ZEROS, jobs

AXES = ('foreground_bytes', 'foreground_reads', 'combined_bytes', 'combined_reads')


def sha(path):
    with path.open('rb') as src:
        return file_digest(src, 'sha256').hexdigest()


def branch_for(anchor, orientation):
    data = json.dumps(anchor, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()
    return (sum(data) + orientation) & 1


def verify(out):
    cfg = read(out / 'freeze.json')['cfg']
    lock, start, end = (read(out / name) for name in ('action-lock.json', 'settlement-open.json', 'settlement-lock.json'))
    assert lock['locked_ns'] < start['opened_ns'] < end['closed_ns']
    assert start['action'] == sha(out / 'action-lock.json') and lock['count'] == 12
    assert lock['predictions'] == sha(out / 'forecasts.jsonl.gz') and lock['freeze'] == sha(out / 'freeze.json')
    assert all(sha(out / name) == fingerprint for name, fingerprint in end['files'].items())
    plans, links = jobs(out, cfg)
    assert links == read(out / 'links.json') and len(links) == 120
    settled = raw(out / 'native.jsonl.gz')
    assert plans.keys() == settled.keys() and len(settled) == end['count'] == 560
    catalogs = read(out / 'catalog.json')
    official = read(out / 'verified.json')
    capacity = read(out / 'capacity-bound.json')
    costs = defaultdict(dict)
    counts = defaultdict(Counter)
    dedup = defaultdict(set)
    pair_diff = defaultdict(list)
    for key, plan in plans.items():
        receipt = settled[key]
        assert receipt['allocated'] <= 32768 and receipt['native_network_blocked'] and receipt['isolated_children'] == 3
        assert [row[0] for row in receipt['prewarm']] == plan['plan']
        first, second, _ = plan['requests']
        assert first[0] == second[0] and first[1] % 2 == 0 and second[1] == first[1] + 1
        outputs = [child['answer'] for child in receipt['children']]
        assert len(outputs) == 3 and outputs[0][0] == outputs[1][0] and outputs[0][1] != outputs[1][1]
        for (_, param), output in zip(plan['requests'], outputs, strict=True):
            assert output[1] == branch_for(output[0], param % 2)
        residents = set(plan['plan'])
        for child in receipt['children']:
            assert all(bool(hit) == (name in residents) for name, _, _, hit in child['events'])
    for world, _, _, pinned in links:
        baseline = signature(settled[pinned['empty']])
        for arm, key in pinned.items():
            assert signature(settled[key]) == baseline
            previous = costs[world].get(arm, np.zeros(4, dtype=np.int64))
            costs[world][arm] = previous + cost(settled[key])
        windows = [set(item[0] for item in events) for _, events in baseline]
        difference = len(windows[0] ^ windows[1])
        assert difference > 0
        pair_diff[world].append(difference)
        loads = Counter(item[0] for _, events in baseline for item in events)
        counts[world][tuple(sorted(loads.items()))] += 1
        dedup[world].add(pinned['empty'])
    report = {}
    for world, total in costs.items():
        data = official['panels'][world]
        covers = len(pair_diff[world])
        assert covers == 60 and len(dedup[world]) == 20
        assert isclose(sum(pair_diff[world]) / covers, data['branch']['mean_symmetric_paths'])
        assert all(isclose(totals[i]/covers, data['mean'][arm][axis], abs_tol=1e-9)
                   for arm, totals in total.items() for i, axis in enumerate(AXES))
        bias = (total['default'] - total['correct']) / total['empty']
        base_b, base_n = map(int, total['empty'][:2])
        zero_b = min(int(total[arm][0]) for arm in ZEROS)
        zero_n = min(int(total[arm][1]) for arm in ZEROS)
        catalog = catalogs[world]
        quanta = [(entry['packed_size'] + cfg['index_bytes'] + cfg['capacity_quantum'] - 1)
                  // cfg['capacity_quantum'] for entry in catalog]
        sizes = np.array([entry['size'] for entry in catalog], dtype=np.int64)
        available = cfg['payload_budget'] // cfg['capacity_quantum']
        demand = [(np.array([dict(entries).get(entry['path'], 0) for entry in catalog]), frequency)
                  for entries, frequency in counts[world].items()]
        envelope = []
        for i in range(41):
            prices = i * base_n * sizes + (40 - i) * base_b
            oracle = sum(n * exact_saved(quanta, count * prices, available) for count, n in demand)
            reference = i * base_n * (base_b - zero_b) + (40 - i) * base_b * (base_n - zero_n)
            envelope.append((oracle - reference) / (40 * base_b * base_n))
        best = min(range(41), key=envelope.__getitem__)
        expected = capacity[world]
        assert best / 40 == expected['bound']['weight'] and len(demand) == expected['distinct_real_demand']
        assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(
            (envelope[best], envelope[-1], envelope[0]),
            (expected['bound']['joint'], expected['pure_byte_capacity'], expected['pure_count_capacity']), strict=True))
        report[world] = dict(independent_pairs=len(dedup[world]), differing_windows=covers,
                             mean_different_paths=sum(pair_diff[world]) / covers,
                             default_comparison=dict(zip(AXES, bias.tolist(), strict=True)),
                             maximum_joint_improvement=envelope[best], byte_weight=best / 40,
                             byte_only_bound=envelope[-1], read_only_bound=envelope[0],
                             engineering=data['engineering'], strict=data['strict'])
    return dict(actual_windows=len(links), native_waves=len(settled), native_children=3 * len(settled),
                forecast_before_settlement=True, independent_return_formula=True, worlds=report)


if __name__ == '__main__':
    print(json.dumps(verify(Path(sys.argv[1])), indent=2, sort_keys=True))
