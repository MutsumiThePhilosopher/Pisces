"""Score the frozen resource and admission boundary from signed readbacks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name('provider-cadence-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PLAN['arms']):
        raise ValueError('expected each frozen cadence arm exactly once')
    results = {}
    for row in rows:
        name = row['arm']
        rule = PLAN['arms'][name]
        expected = [rule['shown'], True]
        shown, receipts = row['shown'], row['receipts']
        expected_offsets = [0, rule['retry_ms']][:rule['prior_calls']]
        digest = sha256(json.dumps({'view': json.dumps(expected)}).encode()).hexdigest()
        admission = (row['admission'] == rule['admission'] and len(receipts) == rule['prior_calls']
                     and all(r['ref'] and r['accounting'] == 'known' and r['state'] == 'completed' and r['presented']
                             for r in receipts)
                     and [r['at'] - receipts[0]['at'] for r in receipts] == expected_offsets
                     and row['live'] == ('rate_limit' if rule['shown'] is False else 'ready'))
        view = (row['projection'] is rule['projection'] and shown['indicators'] == row['observed'] == expected
                and row['sampled_at'] == rule['sample_ms'] and shown['at'] == rule['presentation_ms']
                and shown['authority'] is None and shown['h02'] == row['h02']
                and row['readback_sha256'] == digest)
        effects = (row['observer'] == 'observer' and bool(row['readback']) and row['presented']
                   and row['terminal'] == 'completed' and row['accounting'] == 'known' and row['publications'] == 1
                   and row['calls'] == [rule['prior_calls'], 1] and row['total'] == rule['prior_calls'] + 1
                   and row['stopped'] and not row['pending'] and row['grant'] and row['replay'] and row['external'] == 0)
        results[name] = dict(pass_=bool(admission and view and effects), admission_matches=admission,
                             view_matches=view, effects_match=effects, projection=row['projection'],
                             shown=shown['indicators'], signed_readback=row['observed'], admission=row['admission'],
                             current_admission=row['live'])
    failures = sorted(name for name, result in results.items() if not result['pass_'])
    return dict(status='FAIL' if failures else 'PASS', failures=failures, arms=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
