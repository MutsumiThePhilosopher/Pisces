"""Independently compare semantic and serialized routes with the same native work."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from check_ni5_return_intervention import native, parity, prefix, read, suffix, verify_costs


def semantic(anchor, result):
    if anchor in ('address', 'arithmetic', 'configuration', 'ledger'):
        return int(result[1])
    if anchor == 'calendar':
        return datetime.fromisoformat(result[0]).month
    if anchor == 'requirement':
        return int(result[1].split('.', 1)[0])
    if anchor == 'mail':
        return int(result[1].removeprefix('Data ').strip())
    if anchor == 'statistics':
        return int(result[0] // 1)
    if anchor == 'plist':
        return result['items'][0]
    if anchor == 'yaml':
        return result['work']['amount']
    return result[{'model': 'number', 'record': 'rows'}[anchor]]


def check_window(jobs, records, predicate):
    first, second = (records[jobs[key]]['children'] for key in ('empty', 'other-bit'))
    anchor, _, returns, events = prefix(first[0])
    values = [semantic(anchor, value) % 2 if predicate == 'typed' else parity(value) for value in returns]
    opposite = next((index for index, value in enumerate(values) if value != values[0]), 0)
    sham = next((index for index, value in enumerate(values)
                 if value == values[0] and returns[index] != returns[0]), 0)
    counts = Counter(opposite=bool(opposite), same=bool(sham), changed=0, controls=0)
    tails = {}
    for actual, replacement in (first, second):
        orientation = actual['orientation']
        placebo, clamp = records[jobs[f'sham-clamp/{orientation}']]['children']
        for child, mode, donor in zip((actual, replacement, placebo, clamp),
                                       ('actual', 'replace', 'sham', 'clamp'), (0, opposite, sham, opposite), strict=True):
            assert child['predicate'] == predicate and child['orientation'] == orientation and child['mode'] == mode
            assert prefix(child) == prefix(actual) == prefix(first[0])
            assert child['used_return_index'] == donor
            expected = values[0 if mode == 'clamp' else donor] ^ orientation
            assert child['route'] == expected
            assert [item[1] for item in child['downstream']] == list(range(child['parameter'] + 2,
                                                                          child['parameter'] + 2 + len(child['downstream'])))
        assert suffix(actual) == suffix(placebo) == suffix(clamp)
        counts['controls'] += 2
        old_paths = {row[1] for row in suffix(actual)[2]}
        new_paths = {row[1] for row in suffix(replacement)[2]}
        counts['changed'] += old_paths != new_paths
        tails[actual['route']] = suffix(actual)
    assert set(tails) == {0, 1}
    return (anchor, returns, events, tails), counts


def audit(root):
    raw = native(root / 'native.jsonl.gz')
    report = read(root / 'verified.json')
    config = read(root / 'freeze.json')['cfg']
    rows = read(root / 'links.json')
    assert len(raw) == report['waves'] and len(rows) == report['matched_selector_windows']
    coverage = {world: Counter() for world in report['panels']}
    missing = {world: Counter() for world in report['panels']}
    for row in rows:
        if row['seed'] != config['seeds'][0]:
            continue
        world, jobs = row['world'], row['jobs']
        actual, typed = check_window(jobs['typed'], raw, 'typed')
        baseline, legacy = check_window(jobs['legacy'], raw, 'legacy')
        assert actual == baseline
        if not legacy['opposite']:
            missing[world][actual[0]] += 1
        coverage[world].update(windows=1, typed_donors=typed['opposite'], legacy_donors=legacy['opposite'],
                               typed_changed=typed['changed'], legacy_changed=legacy['changed'],
                               typed_same=typed['same'], legacy_same=legacy['same'],
                               typed_controls=typed['controls'], legacy_controls=legacy['controls'],
                               restored=max(0, typed['opposite'] - legacy['opposite']),
                               lost=max(0, legacy['opposite'] - typed['opposite']))
    for world, counts in coverage.items():
        typed = report['panels'][world]['causal']
        legacy = report['legacy'][world]
        assert dict(counts) == dict(windows=typed['windows'], typed_donors=typed['opposite_donors'],
                                    legacy_donors=legacy['opposite'], typed_changed=typed['changed'],
                                    legacy_changed=legacy['changes'], typed_same=typed['same_donors'], legacy_same=legacy['same'],
                                    typed_controls=typed['controls_matching'], legacy_controls=legacy['controls'],
                                    restored=legacy['restored'], lost=legacy['lost'])
        assert dict(missing[world]) == report['missing_donor_fields']['legacy'][world]
    typed_links = [row | {'jobs': row['jobs']['typed']} for row in rows]
    verify_costs(raw, typed_links, config, report['panels'])
    return dict(waves=len(raw), coverage={k: dict(v) for k, v in coverage.items()}, cost_axes_checked=4,
                verdicts={key: report[key] for key in ('causal', 'engineering', 'strict')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    print(json.dumps(audit(parser.parse_args().results), indent=2, sort_keys=True))
