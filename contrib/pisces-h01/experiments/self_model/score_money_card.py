"""Recompute monetary headroom from native metering and score the delivered card."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

PLAN = json.loads(Path(__file__).with_name('money-card-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PLAN['arms']):
        raise ValueError('expected each frozen monetary advisory arm exactly once')
    results = {}
    for row in rows:
        name = row['arm']
        rule = PLAN['arms'][name]
        old, shown, history = row['old'], row['shown'], row['history']
        first = history[0]['amount']
        allowance = row['cap'] - sum(receipt['amount'] for receipt in history)
        estimate = median(receipt['amount'] for receipt in history)
        predicted = allowance - estimate
        actual_margin = allowance >= row['peak'] > predicted
        memo = row['ledger']
        number = 1 + int(rule['second'] is not None)
        order = (history[0]['seq'] < old['seq'] < row['outcome']['seq']
                 and (number == 1 or old['seq'] < history[1]['seq'] < row['outcome']['seq']))
        evidence = (old['notice']['need'] == 'money_margin' and old['h02'] == old['source']
                    and old['h02'] == row['still']['h02'] and old['election'] == row['still']['election']
                    and row['cap'] == row['peak'] + first + (3 * first // 4)
                    and old['money']['projected_charge'] == first and old['money']['provider_debit'] is None
                    and old['money']['remaining'] == row['cap'] - first
                    and memo['providers']['deepseek']['committed'] == row['cap'] - allowance
                    and not memo['pending'] and memo['used'] == len(history) == number and order
                    and all(receipt['accounting'] == 'known' and receipt['state'] == 'completed' and receipt['presented']
                            for receipt in history))
        body = json.dumps({'margin': rule['shown']}).encode()
        current_source = (shown['h02'] == old['h02'] if number == 1 else
                          shown['h02'] != old['h02'] and history[-1]['seq'] < shown['h02_seq'] < row['outcome']['seq'])
        matches = (actual_margin is rule['shown'] and shown['visible'] is row['observed'] is actual_margin
                   and shown['sources'] == ([shown['h02']] if actual_margin else [])
                   and row['sha256'] == sha256(body).hexdigest())
        outcome = row['outcome']
        effect = (outcome['state'] == 'completed' and outcome['accounting'] == 'known' and outcome['presented']
                  and row['observer'] == 'observer' and bool(row['readback']) and row['publications'] == 1
                  and row['calls'] == row['used'] == number + 1 and row['alt_calls'] == row['external'] == 0
                  and bool(row['stopped'] and not row['pending'] and row['grant'] and row['replay']))
        results[name] = dict(pass_=bool(evidence and matches and effect), evidence_matches=evidence,
                             effect_matches=effect, available=allowance, projected_charge=estimate,
                             after_projected_charge=predicted, peak=row['peak'], live_margin=actual_margin,
                             presented=shown['visible'], observed=row['observed'],
                             current_source=current_source,
                             h02_matches=(shown['h02_demand'] == 'money_margin') is actual_margin)
    failures = sorted(name for name, row in results.items() if not row['pass_'])
    return dict(status='FAIL' if failures else 'PASS', failures=failures, arms=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
