"""Check the timing boundary and compare held-out calibrated latency errors."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

PLAN = json.loads(Path(__file__).with_name('cpu-latency-calibration-protocol.json').read_text())


def duration(work):
    return work['end_ns'] - work['start_ns']


def total(operations):
    cycles, last = divmod(operations, 256)
    return cycles*sum(i*(i%64) for i in range(256)) + sum(i*(i%64) for i in range(last))


def verify_work(record, operations):
    return (duration(record)>0 and len(record['jobs'])==2
            and all(j['cpu_ns']>0 and j['result']==total(operations) for j in record['jobs']))


def score(path):
    row, = (json.loads(line) for line in path.read_text().splitlines())
    train, test, commit = row['calibration'], row['heldout'], row['committed_ns']
    if [r['width'] for r in train]!=PLAN['calibration_order'] or [[r['width'],r['operations']] for r in test]!=PLAN['holdout']:
        raise ValueError('the predeclared calibration and holdout order must match')
    size = PLAN['calibration_operations_per_worker']
    failures = []
    if not all(r['work']['end_ns']<commit and verify_work(r['work'],size) for r in train):
        failures.append('calibration must finish before predicting equal workloads')
    observed = {w:median(duration(r['work']) for r in train if r['width']==w) for w in (1,2)}
    if row['rates_ns']!={str(k):v for k,v in observed.items()}:
        failures.append('frozen calibration differs from measured prior samples')
    for r in test:
        w, count, work = r['width'], r['operations'], r['work']
        multiplier = count / size
        one = observed[1] * multiplier
        estimates = dict(width_calibrated=observed[w]*multiplier, fixed_one_cpu=one,
                         linear_ceiling=one/w, swapped_width_calibration=observed[3-w]*multiplier)
        reading = r['visible']
        if (not commit<r['predicted_ns']<work['start_ns'] or r['forecasts']!=estimates or not r['cited']
                or r['source']!=r['model_source'] or reading['value']!=1000*w or reading['confidence']!='estimated'
                or not verify_work(work,count)):
            failures.append('invalid pre-execution H02 evidence, estimate or independently completed work')
    if (not row['restored'] or not row['replay'] or row['quota']<2000 or row['model_calls'] or row['actions']
            or row['permits_before']!=row['permits_after']):
        failures.append('the original CPU scope, journal or budget changed')
    errors = {n:[abs(r['forecasts'][n]-duration(r['work'])) for r in test] for n in PLAN['models']}
    total_mae = {n:mean(e) for n,e in errors.items()}
    by_size = {size:{n:mean(e for r,e in zip(test,mae,strict=True) if r['operations']==size)
                     for n,mae in errors.items()} for size in sorted({r['operations'] for r in test})}
    fixed = total_mae['fixed_one_cpu']
    improvement = (fixed-total_mae['width_calibrated'])/fixed if fixed else 0.
    gates = dict(relative_gain=improvement>=PLAN['minimum_relative_mae_gain_vs_fixed'],
                 all_lengths=all(r['width_calibrated']<=r['fixed_one_cpu'] for r in by_size.values()),
                 lower_than_linear=total_mae['width_calibrated']<total_mae['linear_ceiling'])
    return dict(status='PASS' if not failures and all(gates.values()) else 'FAIL', failures=failures, gates=gates,
                overall_mae_ns=total_mae, by_length_mae_ns=by_size, relative_gain_vs_fixed=improvement,
                calibrated_workload_sizes=len(by_size), external_model_calls=0, scheduler_effect='NOT_RUN')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    print(json.dumps(score(parser.parse_args().trace), sort_keys=True, indent=2))
