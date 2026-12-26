"""Score a preset CPU-work latency extrapolation and its actual control arms."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

PLAN = json.loads(Path(__file__).with_name('cpu-throughput-protocol.json').read_text())


def elapsed(batch):
    return batch['end_ns'] - batch['start_ns']


def work_result():
    count = PLAN['operations_per_worker']
    cycles, remainder = divmod(count, 256)
    period = sum(i * (i % 64) for i in range(256))
    left = sum(i * (i % 64) for i in range(remainder))
    return cycles * period + left


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(r['arm'] for r in rows) != sorted(PLAN['arms']):
        raise ValueError('both protocol arms must produce one complete trace')
    arms, failures = {}, []
    expected_widths = [width for pair in PLAN['order'] for width in pair]
    total = work_result()
    for r in rows:
        arm = r['arm']
        full = arm == 'full'
        fixed = mean(job['cpu_ns'] for job in r['warmup']['jobs']) * PLAN['workers']
        if (r['calls'] or r['actions'] or not r['replay'] or r['before_permits'] != r['after_permits']
                or r['width_after_restore'] != r['width_initial'] or fixed != r['fixed_ns']
                or r['actual_quota'] < 2000):
            failures.append(f'{arm}: resource scope, workload calibration or restored state differs')
        measured = r['measurements']
        if [row['width'] for row in measured] != expected_widths:
            raise ValueError('missing or reordered matched CPU pairs')
        for batch in [r['warmup'], *(row['result'] for row in measured)]:
            if (elapsed(batch) <= 0 or len(batch['jobs']) != PLAN['workers']
                    or any(job['cpu_ns'] <= 0 or job['result'] != total for job in batch['jobs'])):
                failures.append(f'{arm}: unequal work or invalid clocks')
        for m in measured:
            width = m['width']
            visible = m['visible']
            if (m['sampled'] != 1000*width or not m['cited'] or m['prediction_ns'] >= m['result']['start_ns']
                    or m['forecast_ns'] != (fixed/width if full else None)
                    or (full and (not visible or visible['value'] != 1000*width or m['bound_source'] != m['source']
                                  or visible['confidence'] != 'estimated'))
                    or (not full and visible is not None)):
                failures.append(f'{arm}: pre-execution estimate differs from the signed H02 scope')
        paired = [dict((row['width'],elapsed(row['result'])) for row in measured[i:i+2]) for i in range(0,len(measured),2)]
        speeds = [p[1]/p[2] for p in paired]
        output = dict(speedups=speeds, median_speedup=median(speeds), faster_pairs=sum(speed>1 for speed in speeds))
        if full:
            estimated = mean(abs(elapsed(m['result'])-m['forecast_ns']) for m in measured)
            baseline = mean(abs(elapsed(m['result'])-fixed) for m in measured)
            output |= dict(h02_mae_ns=estimated, fixed_one_cpu_mae_ns=baseline,
                           relative_mae_reduction=(baseline-estimated)/baseline if baseline else 0)
        arms[arm] = output
    full = arms['full']
    gates = dict(faster_pairs=full['faster_pairs']>=PLAN['minimum_faster_two_cpu_pairs'],
                 median_speedup=full['median_speedup']>=PLAN['minimum_median_speedup'],
                 relative_error=full['relative_mae_reduction']>=PLAN['minimum_relative_mae_reduction_vs_one_cpu'])
    return dict(status='PASS' if not failures and all(gates.values()) else 'FAIL', gates=gates, failures=failures, arms=arms,
                external_models=0, formal_decision_benefit='NOT_RUN')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    a = parser.parse_args()
    print(json.dumps(score(a.trace), indent=2, sort_keys=True))
