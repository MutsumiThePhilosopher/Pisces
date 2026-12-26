"""Score permit figures at presentation against the signed accounting and readback."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name('permit-card-protocol.json').read_text())


def score(trace):
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PLAN['arms']):
        raise ValueError('require all five predeclared arms exactly once')
    failures, cases = [], {}
    for row in rows:
        arm = row['arm']
        rule = PLAN['arms'][arm]
        start, active, seen = (row[key] for key in ('start', 'active', 'seen'))
        ordinary, observation = row['finished'], row['observation']
        history = row['history']
        amounts = PLAN['history'] + ([PLAN['additional']] if rule['spend'] else [])
        detail = observation['detail']
        value = json.loads(detail.get('value', 'null'))
        expected = rule['shown']
        left = PLAN['calls'] - len(amounts)

        def check(truth, finding):
            if not truth:
                failures.append(f'{arm}: {finding}')

        check([item['amount'] for item in history] == amounts
              and all(x['presented'] and x['state'] == 'completed' and x['accounting'] == 'known' for x in history)
              and start['count'] == [3, 2] and start['output'] == active['output'] == 850
              and start['sequence'] > history[2]['sequence']
              and (not rule['spend'] or start['sequence'] < history[-1]['sequence'])
              and (active['source'] != start['source']) == rule['refresh']
              and active['count'] == ([left,left-1] if rule['refresh'] else [3,2]),
              'frozen H02 or signed consumed permits differ')
        check(row['left'] == left and bool(row['decision']) == rule['defers']
              and (not row['decision'] or active['ref'] == row['decision']), 'optional policy or live permit count differs')
        check(seen['count'] == value == expected and seen['output'] == (850 if expected else None)
              and seen['sources'] == ([active['source']] if expected else []) and seen['presented']
              and seen['remaining'] == left-1 and seen['request'] == ordinary['request'], 'presented permit figures differ')
        digest = sha256(json.dumps({'state': json.dumps(value)}).encode()).hexdigest()
        check(detail.get('sha256') == digest and detail.get('field') == 'state' and observation['ref']
              and observation['producer'] == 'observer' and row['published'] == 1
              and row['effect'] == {'kind':'verified_broker_publication', 'files':1, 'directories':0}
              and ordinary['state'] == 'completed' and ordinary['amount'] == PLAN['explicit']
              and ordinary['accounting'] == 'known' and not row['errors']
              and row['booked'] == row['calls'] == len(amounts)+1 and row['external'] == row['alternate'] == 0
              and row['authorized'] and row['replay'] and row['stopped'] and not row['pending'], 'effect or accounting differs')
        cases[arm] = dict(boot_card=start['count'], selected=active['count'], before=left, shown=seen['count'],
                          readback=value, optional_deferred=bool(row['decision']))
    return dict(status='FAIL' if failures else 'PASS', failures=failures, arms=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
