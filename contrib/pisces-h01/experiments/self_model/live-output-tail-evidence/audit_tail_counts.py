"""Audit three metered risk estimates using exact rational arithmetic."""
from fractions import Fraction
import json
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_text())


def audit(rows, scores, protocol, prior_protocol):
    threshold = prior_protocol['receive'] * protocol['high_usage_fraction']
    flags = [int(row['output'] >= threshold) for row in rows]
    start = prior_protocol['warmup_calls']
    size = len(rows) - start
    alpha, beta = (protocol[name] for name in ('prior_high', 'prior_low'))
    alert = Fraction(str(protocol['alert_probability']))
    assert sum(flags[start:]) == scores['actual_high'] and size == scores['scored']
    estimates = {}
    for name in ('cumulative_all_metered', 'recent_all_metered', 'recent_completed_only'):
        predictions = []
        for i in range(start, len(rows)):
            past = flags[:i]
            if name == 'recent_completed_only':
                past = [b for b, row in zip(past, rows[:i], strict=True) if row['completed']]
            if name != 'cumulative_all_metered':
                past = past[-protocol['history']:]
            predictions.append(Fraction(sum(past) + alpha, len(past) + alpha + beta))
        paired = list(zip(predictions, flags[start:], strict=True))
        brier = float(sum((p - y) ** 2 for p, y in paired) / size)
        positives = sum(p >= alert and y == 1 for p, y in paired)
        negatives = sum(p >= alert and y == 0 for p, y in paired)
        check = scores['metrics'][name]
        assert abs(brier - check['brier']) < 1e-12 and (positives, negatives) == (check['true_high'], check['false_alerts'])
        estimates[name] = dict(brier=brier, detected=positives, false_alerts=negatives)
    return estimates


if __name__ == '__main__':
    data, scored, protocol, prior = map(Path, sys.argv[1:])
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    print(json.dumps(audit(rows, load(scored), load(protocol), load(prior)), indent=2, sort_keys=True))
