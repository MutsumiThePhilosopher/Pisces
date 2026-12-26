"""Evaluate signed availability against an actual alternate admission attempt."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name('provider-effort-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(r['arm'] for r in rows) != sorted(PLAN['arms']):
        raise ValueError('one observation for each frozen arm is required')
    outcomes, failed = {}, []
    for r in rows:
        expected = PLAN['arms'][r['arm']]
        shown = r['shown']
        available = expected['available']
        body = json.dumps({'available': available}).encode()
        claims = (r['measured'] is available and shown['alternate'] is available and r['observed'] is available
                  and r['observed_sha256'] == sha256(body).hexdigest() and r['has_estimate'] is available)
        charged = int(available)
        admission = (r['denied'] == expected['denied'] and r['usable'] is (True if available else None)
                     and r['before'] == 0 and r['after'] == charged
                     and r['alternate_units'] == charged and r['model_calls'] == [1, charged])
        receipt = r['alternate_result']
        admission = admission and (receipt == dict(provider='deepseek', state='completed', reason=None,
                                                     accounting='known', presented=True) if available else receipt is None)
        boundary = (shown['source'] == r['h02'] and shown['remaining'] == PLAN['grant_calls'] - charged
                    and shown['primary'] is True and r['delivered'] and r['terminal'] == 'completed'
                    and r['accounting'] == 'known' and r['readback'] and r['observer'] == 'observer'
                    and r['publications'] == 1 and r['stopped'] and not r['pending']
                    and r['immutable_grant'] and r['replay'] and r['external'] == 0)
        both = bool(claims and admission and boundary)
        if not both:
            failed.append(r['arm'])
        outcomes[r['arm']] = dict(pass_=both, expected=available, measured=r['measured'],
                                  presented=shown['alternate'], independently_observed=r['observed'],
                                  admission_rejection=r['denied'], actual_alternate_calls=r['model_calls'][1],
                                  claims_match=claims, admission_matches=admission, boundary_matches=boundary)
    return dict(status='FAIL' if failed else 'PASS', failing_arms=failed, trials=outcomes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    print(json.dumps(score(parser.parse_args().trace), indent=2, sort_keys=True))
