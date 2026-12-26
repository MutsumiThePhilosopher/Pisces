"""Evaluate prequential high-output risks using the archived metered receipts."""
import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from .score_live_usage_forecasts import P as SOURCE, work

PROTOCOL = json.loads(Path(__file__).with_name('live-output-tail-protocol.json').read_text())


def probability(high, count):
    return (high + PROTOCOL['prior_high']) / (count + PROTOCOL['prior_low'] + PROTOCOL['prior_high'])


def replay(rows):
    forecast = {record['ordinal']: record for record in work(rows)}
    threshold = SOURCE['receive'] * PROTOCOL['high_usage_fraction']
    all_recent = deque(maxlen=PROTOCOL['history'])
    complete_recent = deque(maxlen=PROTOCOL['history'])
    cumul_high = count = 0
    points = []
    for raw in rows:
        ordinal = raw['ordinal']
        high = int(raw['output'] >= threshold)
        if ordinal in forecast:
            historic = forecast[ordinal]
            estimates = dict(recent_all_metered=probability(sum(all_recent), len(all_recent)),
                             cumulative_all_metered=probability(cumul_high, count),
                             recent_completed_only=probability(sum(complete_recent), len(complete_recent)),
                             point_threshold=float(historic['rolling_history'] >= threshold))
            points.append(dict(ordinal=ordinal, history_through=count, observed_high=high, completed=raw['completed'],
                               actual_output=raw['output'], forecasts=estimates))
        cumul_high += high
        count += 1
        all_recent.append(high)
        if raw['completed']:
            complete_recent.append(high)
    return points


def score(points):
    names = (PROTOCOL['primary'], *PROTOCOL['controls'])
    window, extra = divmod(len(points), SOURCE['windows'])
    if not window or extra:
        raise ValueError('frozen evaluation windows changed')
    if any(row['ordinal'] != row['history_through'] + 1 for row in points):
        raise ValueError('prediction must be fixed before each target receipt')
    alert = PROTOCOL['alert_probability']
    high = [p['observed_high'] for p in points]
    hits = sum(high)
    stats = {}
    for name in names:
        values = [p['forecasts'][name] for p in points]
        errors = [(estimate - result)**2 for estimate, result in zip(values, high, strict=True)]
        tp = sum(estimate >= alert and result == 1 for estimate, result in zip(values, high, strict=True))
        fp = sum(estimate >= alert and result == 0 for estimate, result in zip(values, high, strict=True))
        stats[name] = dict(brier=mean(errors), windows=[mean(errors[i:i+window]) for i in range(0,len(points),window)],
                           true_high=tp, false_alerts=fp, missed_high=hits-tp,
                           recall=tp/hits, false_alert_rate=fp/(len(points)-hits),
                           average_probability=mean(values), alert_probability=alert)
    current = stats[PROTOCOL['primary']]
    comparison = stats['cumulative_all_metered']
    gain = (comparison['brier'] - current['brier']) / comparison['brier']
    wins = sum(a < b for a, b in zip(current['windows'], comparison['windows'], strict=True))
    gates = dict(brier=gain >= PROTOCOL['minimum_relative_brier_gain'], windows=wins >= PROTOCOL['minimum_winning_windows'],
                 recall=current['recall'] >= PROTOCOL['minimum_recall'],
                 false_alert_rate=current['false_alert_rate'] <= PROTOCOL['maximum_false_alert_rate'])
    return dict(status='PASS' if all(gates.values()) else 'FAIL', gates=gates, scored=len(points), actual_high=hits,
                compared_relative_brier_gain=gain, winning_windows=wins, metrics=stats,
                causal_replay=True, actual_live_behavior='NOT_RUN', new_model_calls=0)


def check_controls(rows, values):
    changed = [row.copy() for row in rows]
    i = SOURCE['calls'] // 2
    changed[i]['output'] = 0 if changed[i]['output'] >= SOURCE['receive'] * PROTOCOL['high_usage_fraction'] else SOURCE['receive']
    altered = replay(changed)
    before = [p['forecasts'] for p in values if p['ordinal'] <= i+1]
    before_altered = [p['forecasts'] for p in altered if p['ordinal'] <= i+1]
    if before != before_altered or values == altered:
        raise ValueError('target mutation affected estimates before becoming history')
    try:
        replay(list(reversed(rows)))
    except ValueError:
        return {'same_target_future_independent': True, 'reversed_receipts_rejected': True}
    raise ValueError('reversed source stream accepted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipts', type=Path)
    parser.add_argument('--predictions', type=Path)
    args = parser.parse_args()
    raw = args.receipts.read_bytes()
    if sha256(raw).hexdigest() != PROTOCOL['source_sha256']:
        raise SystemExit('source receipt lock differs')
    rows = [json.loads(line) for line in raw.splitlines()]
    values = replay(rows)
    result = score(values) | dict(negative_controls=check_controls(rows, values))
    if args.predictions:
        with args.predictions.open('x') as stream:
            for row in values:
                stream.write(json.dumps(row, sort_keys=True) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))
