"""Recount physical cache receipts and independently bound the two resource axes."""
from collections import Counter, defaultdict
import gzip
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def raw(path):
    with gzip.open(path, 'rt') as stream:
        records = [json.loads(line) for line in stream]
    result = {row['key']: row['result'] for row in records}
    assert len(result) == len(records)
    return result


def signature(result):
    return [(child['answer'], [tuple(event[:3]) for event in child['events']]) for child in result['children']]


def cost(result):
    misses = [size for child in result['children'] for _, size, _, hit in child['events'] if not hit]
    prewarm = [row[1] for row in result['prewarm']]
    return np.array([sum(misses), len(misses), sum(misses) + sum(prewarm), len(misses) + len(prewarm)], dtype=np.int64)


def exact_saved(quanta, values, limit):
    best = np.zeros(limit + 1, dtype=np.int64)
    for size, value in zip(quanta, values, strict=True):
        if value and size <= limit:
            best[size:] = np.maximum(best[size:], best[:-size] + value)
    return int(best[-1])


def audit(current, archive):
    read_axes = ('foreground_bytes', 'foreground_reads', 'combined_bytes', 'combined_reads')
    results = raw(current / 'native.jsonl.gz')
    previous = raw(archive / 'executions.jsonl.gz')
    old_links = {(w, seed, offset): variant['empty'] for w, seed, offset, variant in read(archive / 'links.json')}
    catalogs = read(current / 'catalog.json')
    windows = read(current / 'links.json')
    scored = read(current / 'verified.json')
    ceilings = read(current / 'capacity-bound.json')
    assert {key for *_, variants in windows for key in variants.values()} == results.keys()
    assert len(results) == 1057 and len(windows) == 120
    costs = defaultdict(Counter)
    demand = defaultdict(Counter)
    discarded = defaultdict(Counter)
    bounds = defaultdict(Counter)
    retained = defaultdict(Counter)
    for world, seed, offset, pins in windows:
        empty, static, hybrid = (results[pins[arm]] for arm in ('empty', 'static', 'hybrid'))
        assert static['prewarm'] == hybrid['prewarm'] and static['initial_b'] == hybrid['initial_b']
        logical = signature(empty)
        for arm, key in pins.items():
            record = results[key]
            assert signature(record) == logical and len(record['children']) == record['isolated_children'] == 3
            assert record['native_network_blocked'] and 0 <= record['final_b'] <= record['peak_b'] <= 32768
            costs[world][arm] = costs[world].get(arm, np.zeros(4, dtype=np.int64)) + cost(record)
        historical = signature(previous[old_links[world, seed, offset]])
        for old, new in zip(historical, logical, strict=True):
            demand[world]['comparisons'] += 1
            demand[world]['changed_output'] += old[0] != new[0]
            demand[world]['changed_ordered_logical_reads'] += old[1] != new[1]
        first = {name: hit for name, _, _, hit in static['children'][0]['events']}
        for name, size, _, hit in hybrid['children'][0]['events']:
            if first[name] and not hit:
                discarded[world]['bytes'] += size
                discarded[world]['reads'] += 1
        eligible = {row[0] for row in static['prewarm']} | {row[0] for row in logical[0][1]}
        future = Counter(name for _, events in logical[1:] for name, _, _ in events if name in eligible)
        bounds[world][tuple(sorted(future.items()))] += 1
        for child in static['children'][1:]:
            for _, size, _, hit in child['events']:
                if hit:
                    retained[world]['bytes'] += size
                    retained[world]['reads'] += 1
    independent = {}
    for world, totals in costs.items():
        panel = scored['panels'][world]
        assert all(isclose(float(totals[arm][i]) / 60, panel['means'][arm][axis], abs_tol=1e-9)
                   for arm in totals for i, axis in enumerate(read_axes))
        byte_denom, read_denom = map(int, totals['empty'][:2])
        entries = catalogs[world]
        quanta = [(entry['packed_size'] + 8 + 31) // 32 for entry in entries]
        sizes = np.array([entry['size'] for entry in entries], dtype=np.int64)
        frequencies = [(np.array([dict(items).get(entry['path'], 0) for entry in entries]), n)
                       for items, n in bounds[world].items()]
        envelope = []
        for i in range(41):
            prices = i * read_denom * sizes + (40 - i) * byte_denom
            best = sum(n * exact_saved(quanta, prices * counts, 1024) for counts, n in frequencies)
            matched_static = i * read_denom * retained[world]['bytes'] + (40 - i) * byte_denom * retained[world]['reads']
            envelope.append((best - matched_static) / (40 * byte_denom * read_denom))
        at = min(range(41), key=envelope.__getitem__)
        expect = ceilings[world]
        assert at / 40 == expect['relaxed_joint_upper']['byte_weight']
        assert all(isclose(x, y, abs_tol=1e-12) for x, y in zip(
            (envelope[at], envelope[-1], envelope[0]),
            (expect['relaxed_joint_upper']['joint'], expect['independent_byte_upper'], expect['independent_read_upper']),
            strict=True))
        assert discarded[world] == {'bytes': expect['actual_displaced_first_bytes'], 'reads': expect['actual_displaced_first_hits']}
        assert demand[world] == {'comparisons': 180, 'changed_output': 180, 'changed_ordered_logical_reads': 0}
        effects = (totals['static'] - totals['hybrid']) / totals['empty']
        independent[world] = dict(static_comparison=dict(zip(read_axes, effects.tolist(), strict=True)),
                                  logical_read_comparison=demand[world], first_request_extra=discarded[world],
                                  joint_upper=envelope[at], byte_upper=envelope[-1], read_upper=envelope[0],
                                  byte_weight=at / 40, weights_checked=len(envelope),
                                  engineering=panel['engineering'], strict=panel['strict'])
    return dict(waves=len(results), isolated_children=3 * len(results), windows=len(windows), worlds=independent,
                external_models=0, deploy='NOT_RUN')


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, indent=2))
