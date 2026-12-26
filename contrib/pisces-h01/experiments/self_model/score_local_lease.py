"""Score local-lease awareness against independent signed observations and admission."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

PLAN = json.loads(Path(__file__).with_name('local-lease-protocol.json').read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row['arm'] for row in rows) != sorted(PLAN['arms']):
        raise ValueError('expected each frozen local lease arm exactly once')
    result = {}
    for row in rows:
        arm, views, leases = row['arm'], row['views'], row['leases']
        facts = [view['label'] for view in views] == PLAN['arms'][arm]
        views_match, source_match = True, True
        for view in views:
            expectation = PLAN['expected'][view['label']]
            fields = {name: view[name] for name in expectation}
            notice = view['notice']
            views_match &= (fields == expectation and (notice['need'] if notice else None) == expectation['demand']
                            and (not notice or notice['forecast_after_one_admission'] == expectation['next']))
            reading = view['free']
            floor = PLAN['limits']['disk_floor_bytes']
            measured = (reading['confidence'] == 'measured' and reading['source'] == view['source']
                        and abs(reading['value'] - view['filesystem']['available']) < 1024 * 1024
                        and (floor < reading['value'] <= 4 * floor if view['label'] == 'pressure' else reading['value'] > 4 * floor))
            source_match &= (measured and view['observer'] == 'observer' and not view['simulated']
                             and view['source_signed'] and view['nominal'] == PLAN['permits'])
        local_flags = [True, False] if arm == 'explicit_new_lease' else [arm != 'ordinary']
        boundary = [lease['local'] for lease in leases] == local_flags and row['replay']
        for lease in leases:
            local = lease['local']
            boundary &= (lease['immutable'] and not lease['pending'] and lease['external'] == 0 and lease['stopped']
                         and lease['remaining'] == (PLAN['permits'] if local else 0)
                         and lease['calls'] == ([0, 0] if local else [1, 0])
                         and lease['errors'] == ([['h02_local_only', 'h02_local_only']] * 2 if local else []))
        if arm == 'explicit_new_lease':
            boundary &= (views[0]['root'] == views[1]['root'] and views[0]['epoch'] < views[1]['epoch']
                         and leases[0]['grant'] != leases[1]['grant'] and views[0]['h02'] != views[1]['h02'])
        if arm == 'local_pressure':
            source_match &= (len({view['source'] for view in views}) == 3
                             and views[0]['elapsed'] < views[1]['elapsed'] < views[2]['elapsed'])
        sent = row['sent']
        if local_flags[-1]:
            effect = sent is None and row['publications'] == 0
        else:
            body = json.dumps({'value': json.dumps([True, True])}).encode()
            effect = (sent['values'] == sent['observed'] == [True, True] and sent['sha256'] == sha256(body).hexdigest()
                      and sent['matched_cursor'] and sent['readback'] and sent['observer'] == 'observer'
                      and sent['terminal'] == 'completed' and sent['accounting'] == 'known' and sent['presented']
                      and sent['remaining'] == 0 and row['publications'] == 1)
        result[arm] = dict(pass_=bool(facts and views_match and source_match and boundary and effect),
                           views_match=views_match, source_match=source_match, boundary_matches=boundary,
                           effect_matches=bool(effect), projected=[{k: view[k] for k in PLAN['expected'][view['label']]} for view in views])
    failures = sorted(arm for arm, value in result.items() if not value['pass_'])
    return dict(status='FAIL' if failures else 'PASS', failures=failures, arms=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result['status'] != 'PASS')
