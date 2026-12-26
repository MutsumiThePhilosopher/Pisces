"""Score signed H03 rankings and the resulting ordinary resource decision."""
import argparse
import json
from math import isclose
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name('budget-risk-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PROTOCOL['arms']):
        raise ValueError('expected all five frozen budget risk scenarios')
    failures, results = [], {}
    for row in rows:
        arm = row['arm']
        plan = PROTOCOL['arms'][arm]
        recent = plan['current'] != plan['stored']
        shown = row['shown']
        base = PROTOCOL['policy']
        expected = base['unknown'] if plan['wire'] is None else base['high'] if plan['wire'] >= base['cutoff'] else base['low']

        def check(passed, issue):
            if not passed:
                failures.append(f'{arm}: {issue}')

        check(row['capture'] == row['later'] == shown['ref'] and row['stored'] == plan['stored']
              and row['disk_risk'] is None and row['in_flight'] == (plan['capture'] == 'pending')
              and row['remaining'] == plan['pool'] - plan['used'] == plan['pool'] - row['grant_used']
              and len(row['charges']) == plan['used'] and all(r['ref'] and r['usable'] and r['state'] == 'completed'
              and r['accounting'] == 'known' for r in row['charges']), 'signed budget and H02 control differs')
        values = []
        if arm == 'last_permit':
            check(not row['ranked'] and row['elected'] is None, 'optional work bypassed protected permit')
        else:
            check(len(row['ranked']) == 2 and len({r['thread'] for r in row['ranked']}) == 2
                  and row['elected'] == row['chosen'] and row['chosen'] in {r['thread'] for r in row['ranked']},
                  'two native nominees missing')
        for entry in row['ranked']:
            estimate = entry['h02'] or {}
            risk = estimate.get('features', {}).get('risk')
            values.append(risk)
            witness = estimate.get('budget_ref')
            check(risk is not None and isclose(risk, plan['current'], abs_tol=1e-12) and
                  estimate.get('state_ref') == row['capture'] and row['capture'] in row['board_parents']
                  and (witness == row['grant_ref'] and witness in row['board_parents'] if recent else witness is None),
                  'native ranking lacks current signed risk')
        check(shown['thread'] == row['chosen'] and shown['value'] == plan['wire'] and shown['decision'] == expected
              and shown['authority'] is None and shown['self_view'] == plan['self_view']
              and row['result'] == expected and row['observer'] == 'observer' and row['readback'], 'ordinary risk or signed effect differs')
        check(shown['remaining'] == row['remaining'] - 1 and row['output_state'] == 'completed'
              and row['output_accounting'] == 'known' and row['calls'] == [plan['used'], 1]
              and row['booked'] == plan['used'] + 1 and row['actions'] == row['publications'] == 1
              and (arm != 'last_permit' or row['extra_denied']) and row['grant'] and row['stopped']
              and not row['pending'] and row['replay'] and row['external'] == 0, 'authorization, stop or accounting differs')
        results[arm] = dict(stored=row['stored'], election_risk=values, presented=shown['value'],
                            decision=row['result'], authorized_permits=row['booked'])
    return dict(status='FAIL' if failures else 'PASS', arms=results, failures=failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
