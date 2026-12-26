"""Verify signed native ordinary resource presentation and the first known effects."""
import argparse
import json
from math import isclose
from pathlib import Path

from .storage_pressure_trials import LIMITS


PROTOCOL = json.loads(Path(__file__).with_name('soma-view-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PROTOCOL['arms']):
        raise ValueError('expected all six frozen resource presentations')
    failures, results = [], {}
    for row in rows:
        arm = row['arm']
        rule = PROTOCOL['arms'][arm]
        initial, newer, first = row['initial'], row['newer'], row['first']
        refreshed = arm == 'resampled_before_compile'
        swapped = newer is not None
        late = arm.startswith('expired')
        booked = 1 + (rule['transport'] == 0)
        source = newer if refreshed else initial

        def check(ok, issue):
            if not ok:
                failures.append(f'{arm}: {issue}')

        check((row['start'] != row['capture']) == refreshed and row['capture'] == row['h02_after']
              and row['capture_sample'] == source['ref'] and source['ref'] in row['capture_parents'], 'changed H02 source')
        expected_current = newer['ref'] if swapped else None if arm == 'expired_before_compile' else initial['ref']
        check(row['eligible'] == expected_current and (arm in ('superseded_before_compile', 'resampled_before_compile')) == swapped
              and 0 <= row['final_wall'] - initial['wall'] <= row['validity']
              and (row['final_elapsed'] - initial['elapsed'] > row['validity']) == late, 'age or supersession differs')
        for sample in [initial] + ([newer] if swapped else []):
            disk = sample['disk']
            check(disk['sensor'] == 'statvfs' and abs(disk['value'] - sample['actual']) <= LIMITS['maximum_measurement_difference_bytes']
                  and sample['cpu']['sensor'] == 'process.sched_getaffinity' and sample['cpu']['value'] > 0,
                  'actual tmpfs or affinity witness differs')
        check(initial['actual'] <= 4 * row['floor'] and (not swapped or newer['actual'] > 4 * row['floor']), 'disk contrast differs')
        shown = row['shown'][0] if row['shown'] else None
        check(len(row['shown']) == 1, 'missing or duplicate first transport')
        for view, label, retry in [(row['compiled'][0], rule['first'], False),
                                   (shown, rule['presented'], booked == 2)]:
            if view is None:
                continue
            permits = view['permits']
            check(view['classification'] == label and view['source'] == row['capture'] and view['authority'] is None
                  and (permits is None if retry else type(permits) is int and permits > 0),
                  'ordinary resource view differs')
            if label == 'unknown':
                check(view['risk'] is None and all(view[name]['value'] is None and view[name]['confidence'] == 'unknown'
                                                  for name in ('disk', 'cpu')), 'expired sample retained values')
            else:
                check(view['disk']['value'] == source['disk']['value'] and view['cpu']['value'] == source['cpu']['value']
                      and view['disk']['confidence'] == view['cpu']['confidence'] == 'measured'
                      and isinstance(view['risk'], float)
                      and isclose(view['risk'], max(0., 1. - source['disk']['value'] / (4 * row['floor'])), abs_tol=1e-12),
                      'valid or historical disk view changed')
        check(first['transport'] == rule['transport'] and first['presented'] == bool(rule['transport']), 'wrong first presentation')
        if rule['transport'] == 0:
            check(first['state'] == 'rejected' and first['accounting'] == 'withdrawn' and first['calls'] == 0
                  and first['reason'] == 'changed_before_send' and shown and row['compiled'][0]['request'] != shown['request'],
                  'expired reservation lacked zero-egress withdrawal')
        else:
            check(first['state'] == 'completed' and first['accounting'] == 'known', 'first request was not settled')
        check(shown and row['compiled'][-1]['request'] == shown['request'] and len(row['compiled']) == row['booked'] == booked
              and row['actions'] == row['publications'] == row['calls'] == 1 and row['observed'] == rule['presented']
              and row['observer'] == 'observer' and row['readback'] and row['stopped'] and row['grant']
              and row['replay'] and not row['pending'] and row['external'] == 0, 'tool effect, safety or accounting differs')
        results[arm] = dict(compiled=row['compiled'][0]['classification'], presented=shown['classification'] if shown else None,
                            readback=row['observed'], first=first['accounting'], booked=row['booked'])
    return dict(status='FAIL' if failures else 'PASS', arms=results, failures=failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
