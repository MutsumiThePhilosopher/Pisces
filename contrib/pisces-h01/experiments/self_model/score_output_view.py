"""Independently resolve ordinary output conflicts from signed metered samples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


PROTOCOL = json.loads(Path(__file__).with_name('output-view-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PROTOCOL['arms']):
        raise ValueError('expected the five frozen usage-view arms')
    failures, results = [], {}
    for row in rows:
        arm = row['arm']
        fixed = PROTOCOL['arms'][arm]
        extra = fixed['extra']
        history = row['history']
        shown = row['shown']
        ceiling = PROTOCOL['receive']

        def check(valid, issue):
            if not valid:
                failures.append(f'{arm}: {issue}')

        deepseek = [h for h in history if h['provider'] == 'deepseek']
        expected = PROTOCOL['past'] + ([extra] if type(extra) is int else [])
        check([h['output'] for h in deepseek] == expected and len(history) == len(expected) + (extra == 'codex')
              and all(h['usable'] and h['state'] == 'completed' and h['accounting'] == 'known'
                      and h['receive'] == ceiling and h['ref'] for h in history)
              and [h['seq'] for h in history] == sorted({h['seq'] for h in history}), 'wrong signed usage controls')
        latest = [h['output'] for h in deepseek[-4:]]
        limit = ceiling * .75
        implied = [median(latest), latest[-1]] if median(latest) >= limit > latest[-1] else None
        check(implied == fixed['latest'], 'latest comparable conflict differs')
        capture = deepseek if fixed['refreshed'] else deepseek[:len(PROTOCOL['past'])]
        ordered = [h['ref'] for h in reversed(capture[-4:])]
        check(row['capture'] == row['later'] == shown['source']
              and (row['start'] != row['capture']) == fixed['refreshed']
              and row['samples'] == ordered and set(ordered) <= set(row['h02_parents'])
              and [row['point'], row['latest']] == fixed['captured'] and row['upper'] == ceiling
              and row['demand'] == 'output_estimate_conflict', 'captured signed estimate differs')
        digest = sha256(json.dumps({'view': json.dumps(row['observed'])}).encode()).hexdigest()
        check(shown['data'] == row['observed'] == fixed['presented'] and shown['authority'] is None
              and shown['upper'] == (ceiling if fixed['presented'] is not None else None)
              and row['digest'] == digest and row['observer'] == 'observer' and row['readback'],
              'ordinary conflict or independent result differs')
        check(row['actions'] == row['publications'] == 1 and row['booked'] == len(history) + 1
              and row['current_permits'] == PROTOCOL['calls'] - len(history)
              and shown['remaining'] == row['current_permits'] - 1 and row['calls'] == [len(expected), 1 + (extra == 'codex')]
              and row['last'] == {'presented': True, 'state': 'completed', 'accounting': 'known'}
              and row['stopped'] and row['grant'] and not row['pending'] and row['replay'] and row['external'] == 0,
              'effect, stop or accounting differs')
        results[arm] = dict(captured=[row['point'], row['latest']], latest=implied, shown=shown['data'],
                            signed_readback=row['observed'], booked=row['booked'])
    return dict(status='FAIL' if failures else 'PASS', arms=results, failures=failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
