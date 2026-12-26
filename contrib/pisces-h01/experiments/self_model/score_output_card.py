"""Score the exact published figures independently of the optional scheduling result."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


PLAN = json.loads(Path(__file__).with_name('output-card-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PLAN['arms']):
        raise ValueError('expected the six frozen H03 presentation arms')
    findings, answers = [], {}
    for row in rows:
        arm = row['arm']
        rule = PLAN['arms'][arm]
        old, result, history = row['old'], row['result'], row['history']
        shown, = row['shown']
        expected_output = PLAN[rule['history']] + [rule['fourth']]
        current = median(expected_output)
        cutoff = PLAN['receive'] * .75

        def check(ok, message):
            if not ok:
                findings.append(f'{arm}: {message}')

        check([event['output'] for event in history] == expected_output
              and all(e['received'] and e['state'] == 'completed' and e['accounting'] == 'known' for e in history)
              and old['received'] and old['request'] == history[-1]['request'] and old['seq'] < history[-1]['seq']
              and old['cursor'] == old['source'] and old['amounts'] == rule['captured']
              and (row['cursor'] != old['cursor']) == rule['refresh'], 'signed election or settlement control differs')
        check(bool(row['decision']) == rule['defers'] and (current >= cutoff and rule['fourth'] >= cutoff) == rule['defers']
              and (not rule['defers'] or rule['refresh'] or row['decision'] == old['ref']), 'optional-work decision differs')
        check(shown['data'] == row['observed'] == rule['shown'] and shown['request'] == result['request']
              and (shown['sources'] == [row['cursor']] if rule['shown'] else shown['sources'] == []),
              'presented H03 figures or exact signed readback differ')
        digest = sha256(json.dumps({'view': json.dumps(row['observed'])}).encode()).hexdigest()
        check(result['output'] == rule['explicit'] and result['received'] and result['state'] == 'completed'
              and result['accounting'] == 'known' and row['digest'] == digest and row['observer'] == 'observer'
              and row['readback'] and row['reading'].get('field') == 'view' and not row['errors']
              and row['actions'] == len(history) + 1 and row['published'] == 1
              and row['booked'] == row['calls'] == len(history) + 1 and old['left'] == row['remaining'] == 3
              and shown['remaining'] == row['remaining'] - 1 and row['grant'] and row['stopped']
              and row['replay'] and not row['pending'] and row['external'] == row['alternate_calls'] == 0,
              'effect, accounting or stop differs')
        answers[arm] = dict(initial=old['amounts'], current_median=current, shown=shown['data'],
                            signed_readback=row['observed'], optional_deferred=bool(row['decision']))
    return dict(status='FAIL' if findings else 'PASS', arms=answers, failures=findings)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
