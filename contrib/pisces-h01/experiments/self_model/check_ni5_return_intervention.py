"""Audit native return substitution and the physical cache ledger from raw records."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def native(path):
    with gzip.open(path, 'rt') as stream:
        records = [json.loads(line) for line in stream]
    indexed = {row['key']: row['result'] for row in records}
    assert len(indexed) == len(records)
    return indexed


def parity(value):
    rendered = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return sum(rendered.encode('ascii')) % 2


def prefix(child):
    return (child['anchor'], child['parameter'], child['prefix_returns'],
            [row[:4] for row in child['events'] if row[0] == 0])


def suffix(child):
    return (child['route'], child['downstream'], [row[:4] for row in child['events'] if row[0] > 0])


def causal_grid(waves, links, grid, offsets):
    counts = Counter()
    for link in links:
        jobs = link['jobs']
        children = [waves[jobs[name]]['children'] for name in ('empty', 'other-bit', 'sham-clamp/0', 'sham-clamp/1')]
        all_children = [child for pair in children for child in pair]
        assert all(prefix(child) == prefix(all_children[0]) for child in all_children)
        values = all_children[0]['prefix_returns']
        parities = list(map(parity, values))
        other = next((i for i in range(1, len(values)) if parities[i] != parities[0]), 0)
        same = next((i for i in range(1, len(values)) if values[i] != values[0] and parities[i] == parities[0]), 0)
        changed = path_count = byte_count = 0
        for main, controls in zip(children[:2], children[2:], strict=True):
            actual, replaced = main
            sham, clamp = controls
            assert [child['mode'] for child in main + controls] == ['actual', 'replace', 'sham', 'clamp']
            assert [child['used_return_index'] for child in main + controls] == [0, other, same, other]
            assert len({child['orientation'] for child in main + controls}) == 1
            assert suffix(actual) == suffix(sham) == suffix(clamp)
            if other:
                assert actual['route'] != replaced['route']
            else:
                assert suffix(actual) == suffix(replaced)
            before = {row[1]: row[2] for row in suffix(actual)[2]}
            after = {row[1]: row[2] for row in suffix(replaced)[2]}
            delta = before.keys() ^ after.keys()
            changed += bool(delta)
            path_count += len(delta)
            byte_count += sum(before.get(path, after.get(path)) for path in delta)
        assert children[0][0]['orientation'] != children[1][0]['orientation']
        if other:
            assert suffix(children[0][0]) == suffix(children[1][1])
            assert suffix(children[1][0]) == suffix(children[0][1])
        else:
            structures = set()
            for value, offset in zip(values, (0, *offsets), strict=True):
                digits = str(all_children[0]['parameter'] + offset)
                text = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
                assert text.count(digits) == 2
                structures.add(text.replace(digits, ''))
            assert len(structures) == 1
            counts[link['world'], all_children[0]['anchor']] += 1
        expected = grid[link['world'], link['case']]
        assert expected == dict(opposite=bool(other), same=bool(same), matched_controls=4,
                                changed=changed, symmetric_paths=path_count, symmetric_bytes=byte_count)
    return {f'{world}/{anchor}': count for (world, anchor), count in sorted(counts.items())}


def costs(wave, config):
    prewarm = wave['prewarm']
    resident = {item[0] for item in prewarm}
    assert len(resident) == len(prewarm) and wave['isolated_children'] == len(wave['children']) == 2
    assert wave['native_network_blocked'] and not wave['preloaded']
    quantum = config['capacity_quantum']
    occupied = sum(quantum * ((row[3] + config['index_bytes'] + quantum - 1) // quantum) for row in prewarm)
    assert occupied == wave['allocated'] <= config['payload_budget']
    reads = []
    for child in wave['children']:
        for _, path, size, _, hit in child['events']:
            assert hit == (path in resident)
            if not hit:
                reads.append(size)
    return dict(foreground_bytes=sum(reads), foreground_reads=len(reads),
                combined_bytes=sum(reads) + sum(item[1] for item in prewarm), combined_reads=len(reads) + len(prewarm))


def verify_costs(records, links, config, panels):
    by_job = {name: costs(wave, config) for name, wave in records.items()}
    linked = {(row['world'], row['case'], row['seed']): row['jobs'] for row in links}
    for world, panel in panels.items():
        cases = sorted({row['case'] for row in links if row['world'] == world})
        n = len(cases)
        draws = np.random.default_rng(config['bootstrap_seed']).integers(n, size=(config['bootstrap_draws'], n))
        weights = np.array([np.bincount(sample, minlength=n) for sample in draws])
        for axis, means in panel['means'].items():
            arms = {arm: np.array([[by_job[linked[world, case, seed][arm]][axis] for seed in config['seeds']]
                                   for case in cases]) for arm in means}
            assert all(values.mean() == means[name] for name, values in arms.items())
            denominator = arms['empty'][:, 0]
            sample_denominator = np.maximum(1, weights @ denominator)
            for arm, reported in panel['effects'][axis].items():
                savings = arms[arm] - arms['correct']
                change = savings.mean(axis=1)
                point = change.sum() / denominator.sum()
                band = np.quantile((weights @ change) / sample_denominator, (.025, .975))
                assert np.allclose([point, *band], [reported['gain'], reported['lower'], reported['upper']], atol=1e-12, rtol=0)
                assert np.allclose(savings.sum(axis=0) / denominator.sum(), reported['seed_gains'], atol=1e-12, rtol=0)


def audit(root):
    report = read(root / 'verified.json')
    config = read(root / 'freeze.json')['cfg']
    records = native(root / 'native.jsonl.gz')
    links = read(root / 'links.json')
    grid = {(world, group): row for world, group, row in read(root / 'causal-grid.json')}
    assert len(records) == report['waves'] and len(links) == report['world_windows']
    reference = [row for row in links if row['seed'] == config['seeds'][0]]
    missing = causal_grid(records, reference, grid, config['donor_offsets'])
    diagnostic = read(root / 'return-coverage-diagnostic.json')
    assert sum(missing.values()) == sum(cell['windows'] - cell['opposite_donors'] for cell in (
        panel['causal'] for panel in report['panels'].values()))
    assert {key.split('/')[1] for key in missing} == set(diagnostic['formats'])
    assert all(diagnostic['groups'][key]['actual_duplicated_parameter_returns'] == count * (1 + len(config['donor_offsets']))
               for key, count in missing.items())
    verify_costs(records, links, config, report['panels'])
    return dict(waves=len(records), verified_worlds=len(reference), compared_cost_axes=4,
                missing_opposite_donor_by_format=missing, verdicts={name: report[name] for name in ('causal', 'engineering', 'strict')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    print(json.dumps(audit(parser.parse_args().results), indent=2, sort_keys=True))
