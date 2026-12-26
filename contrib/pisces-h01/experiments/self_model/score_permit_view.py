"""Check the frozen permit-view contrast and independently verified effects."""
import argparse
from hashlib import sha256
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name('permit-view-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PROTOCOL['arms']):
        raise ValueError('expected all five frozen scenarios')
    failures = []
    results = {}
    for row in rows:
        arm = row['arm']
        rule = PROTOCOL['arms'][arm]
        intervened = rule['condition'] != 'empty'
        shown, = row['shown']
        before = row['before_stop']
        report = row['ledger']
        remaining = report['remaining']
        lanes = [report['providers'][name]['left'] > 0 for name in ('deepseek', 'codex')]

        def check(valid, problem):
            if not valid:
                failures.append(f'{arm}: {problem}')

        check(report['limit'] == rule['pool'] and report['providers']['deepseek']['limit'] == rule['lane']
              and not report['pending'] and [remaining, *lanes] == rule['ledger'], 'wrong live ledger control')
        check(row['initial'] == rule['initial'] and shown['source'] == row['captured'] == before['h02']
              and shown['authority'] is None and row['snapshot_pending'] == (rule['condition'] == 'sample_inside_call'),
              'wrong historical contrast or unexpected state refresh')
        first = row['first']
        check((first is None and not intervened) or (intervened and first['ref'] and first['usable']
              and first['accounting'] == 'known' and first['state'] == 'completed'), 'preceding signed terminal missing')
        check(shown['view'] == row['observed'] == rule['wire'] and
              shown['confidence'] == ('unknown' if rule['wire'][0] is None else 'measured'), 'wrong presented permit view')
        observed_digest = sha256(json.dumps({'view': json.dumps(row['observed'])}).encode()).hexdigest()
        check(row['observer'] == 'observer' and row['readback'] and row['readback_hash'] == observed_digest
              and row['actions'] == row['publications'] == 1
              and before['remaining'] == shown['remaining_after_booking'] == remaining - 1
              and before['calls'] is None and before['presented'] and before['state'] == 'completed' and before['accounting'] == 'known'
              and (arm != 'last_permit' or before['blocked_extra']) and row['calls'] == [int(intervened), 1]
              and row['grant'] and row['stopped'] and not row['pending'] and row['replay'] and row['external'] == 0,
              'publication, accounting, stop or identity differs')
        results[arm] = dict(historical=row['initial'], pre_reservation=[remaining, *lanes], presented=shown['view'],
                            signed_readback=row['observed'], remaining_after_booking=before['remaining'])
    return dict(status='FAIL' if failures else 'PASS', arms=results, failures=failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
