"""Audit both forecast endpoints and recompute native four-axis costs."""
from collections import defaultdict
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import sys

import numpy as np

from independent import raw, read, signature
from independent_routes import sha
from independent_switch import READ_AXES, METRICS, STATIC_ZEROS, SWITCH_ZEROS, bootstrap, equivalent, strong, tally
from ni5_conditional_demand import RECEIPTS, SYMBOLS, branches
from ni5_refill_guard import jobs
from ni5_triple_transfer import OUT, TRIPLES, unpack


def lines(path):
    with gzip.open(path, 'rt') as src:
        yield from (json.loads(l) for l in src)


def margins(start, menu, sizes, forecast_rates, reserve):
    gained, lost = set(menu)-set(start), set(start)-set(menu)
    added = sum(sizes[i] for i in gained)
    by_endpoint = [fsum([rates[i]*sizes[i] for i in gained] + [-rates[i]*sizes[i] for i in lost])
                   - added*(1+reserve) for rates in forecast_rates]
    return added, by_endpoint


def audit_menus(out, cond, cfg):
    menus = {(r['world'],r['seed'],r['case']): r['plans'] for r in lines(out/'menus.jsonl.gz')}
    entries = read(cond/'catalog.json')
    guards = defaultdict(list)
    held = []
    rotated = [SYMBOLS[tuple(sorted((a,*c)))] for a, _, c in (branches(i,cfg['layout']) for i in range(len(TRIPLES)))]
    first = dict(zip(SWITCH_ZEROS,('zero-guard','zero-count','zero-bytes'),strict=True))
    for batch in lines(cond/'forecasts.jsonl.gz'):
        world, seed, offset = (batch[key] for key in ('world','seed','offset'))
        cat = entries[world]
        sizes = [item['size'] for item in cat]
        low = np.array([item['probabilities'] for item in cat])
        high = low[:,rotated]
        weights = unpack(batch['trace']['result']['logits'])[1]
        for i, mass in enumerate(weights[:batch["count"]]):
            key = world,seed,offset+i
            plan = menus[key]
            held.append(key)
            assert plan['static'][0] == plan['blind'][0] == plan['ungated'][0] == plan['correct'][0]
            assert plan['blind'][1] == plan['blind'][2]
            for arm in (*RECEIPTS,*SWITCH_ZEROS,'blind'):
                initial, *after = plan[arm]
                if arm in first:
                    assert initial == plan[first[arm]][0]
                who = 'zero' if arm in first else ('correct' if arm == 'blind' else arm)
                prior = mass[OUT.index(who)]
                a,b = low@prior,high@prior
                for value, selected in enumerate(after):
                    if set(initial) == set(selected):
                        continue
                    second = (a+b)/2 if arm == 'blind' else (b,a)[value]
                    bought, proof = margins(initial,selected,sizes,(second+a,second+b),cfg['reserve_fraction'])
                    assert min(proof) >= -1e-7
                    guards[world].append((bought,min(proof)))
    assert len(held)==len(set(held))==len(menus)==120
    _, optimistic = margins([0],[1],[100,100],([0,2],[0,.4]),cfg['reserve_fraction'])
    assert sum(optimistic)>0 and min(optimistic)<0
    return {w:dict(changed_menus=len(guards[w]), most_refill_bytes=max((a for a,_ in guards[w]), default=0),
                   minimum_margin=min((m for _,m in guards[w]), default=None)) for w in entries}


def audit_physical(out, cond, parent, archive):
    cfg, queues, links = jobs(out,cond,parent,archive)
    assert links == read(out/'links.json') and len(links)==120
    mark, opened, last = (read(out/name) for name in ('menu-lock.json','settlement-open.json','settlement-lock.json'))
    assert mark['locked_ns'] < opened['opened_ns'] < last['closed_ns'] and opened['lock']==sha(out/'menu-lock.json')
    assert all(sha(out/name)==value for name,value in last['files'].items())
    costs = {}
    records = raw(out/'native.jsonl.gz')
    assert records.keys() == queues.keys() and len(records)==last['count']==625
    worlds = {'purelib':'packages','stdlib':'stdlib'}
    for key, plan in queues.items():
        costs[key] = tally(records[key],plan,worlds[plan['root_kind']])
    arms, changing, zero_menu = defaultdict(dict), defaultdict(int), defaultdict(int)
    for item in links:
        world, selected = item['world'],item['jobs']
        baseline = signature(records[selected['empty']])
        assert all(signature(records[ref])==baseline for ref in selected.values())
        correct = queues[selected['correct']]['menus']
        zero = queues[selected['zero-switch']]['menus']
        changing[world] += correct[0] != correct[1]
        zero_menu[world] += zero[0] != zero[1]
        assert records[selected['zero-switch']]['signal'] == records[selected['correct']]['signal']
        index = item['case'],item['seed']
        assert index not in arms[world]
        arms[world][index] = {arm:costs[ref] for arm,ref in selected.items()}
    official = read(out/'verified.json')['panels']
    audit = {}
    for world, cases in arms.items():
        expected = official[world]
        groups = sorted({g for g,_ in cases})
        rng = np.random.default_rng(cfg['bootstrap_seed'])
        draws = rng.integers(len(groups),size=(cfg['bootstrap_draws'],len(groups)))
        weights = np.array([np.bincount(draw,minlength=len(groups)) for draw in draws])
        data = {arm:np.array([[cases[g,s][arm] for s in cfg['seeds']] for g in groups])
                for arm in next(iter(cases.values())).keys()}
        assert np.all(data['empty']==data['empty'][:,:1,:])
        observed = data['correct']
        actual_switches = int(np.count_nonzero((observed[...,7]>0) | (observed[...,1]!=data['static'][...,1])))
        cost_rises = int(np.count_nonzero(observed[...,2]>data['static'][...,2]))
        assert (expected['signal_changes_menu'],expected['realized_guard_windows'],expected['more_total_bytes_than_static']) == (
            changing[world],actual_switches,cost_rises)
        comparisons = {axis:{} for axis in READ_AXES}
        for arm, rows in data.items():
            means = dict(zip(METRICS,rows.mean(axis=(0,1)),strict=True))
            for metric, value in expected['mean'][arm].items():
                assert isclose(value,means[metric],abs_tol=1e-9)
            if arm == 'correct':
                continue
            for j,axis in enumerate(READ_AXES):
                result = bootstrap(rows[...,j]-observed[...,j],data['empty'][:,0,j%2],weights)
                assert equivalent(result,expected['effects'][axis][arm])
                comparisons[axis][arm] = result
        margin=cfg['noninferior_margin']
        engineering={}
        for arm in ('static','blind','ungated'):
            axes=[comparisons[axis][arm] for axis in READ_AXES]
            engineering[arm]='PASS' if any(strong(r,0) for r in axes[:2]) and all(r['lower']>-margin for r in axes) else 'FAIL'
        strict={}
        for axis in READ_AXES[:2]:
            for arm in (*STATIC_ZEROS,*SWITCH_ZEROS,'swap','shuffle'):
                strict[f'{axis}/{arm}']='PASS' if strong(comparisons[axis][arm],cfg['minimum_gain']) else 'FAIL'
            strict[f'{axis}/literal']='PASS' if comparisons[axis]['literal']['lower']>-margin else 'FAIL'
        assert engineering==expected['engineering'] and strict==expected['strict']
        audit[world] = dict(changed_menus=changing[world],same_signal_zero_changed_menus=zero_menu[world],
                            actual_switches=actual_switches,bytes_worse_than_static=cost_rises,
                            refill_bytes=round(float(observed[...,6].mean()),6),
                            refill_reads=float(observed[...,7].mean()),
                            vs_static={axis:comparisons[axis]['static']['gain'] for axis in READ_AXES},
                            vs_ungated={axis:comparisons[axis]['ungated']['gain'] for axis in READ_AXES},
                            vs_same_signal_count={axis:comparisons[axis]['zero-switch-count']['gain'] for axis in READ_AXES},
                            engineering=engineering,strict='PASS' if set(strict.values())=={'PASS'} else 'FAIL')
    switched = next(row['jobs']['correct'] for row in links if records[row['jobs']['correct']]['switched']['reads'])
    altered=deepcopy(records[switched]); altered['switched']['reads'].pop()
    try:
        tally(altered,queues[switched],worlds[queues[switched]['root_kind']])
    except AssertionError:
        return dict(waves=len(records),children=3*len(records),windows=len(links),retained=audit,
                    menu_audit=audit_menus(out,cond,cfg),missing_refill_rejected=True,two_endpoint_control=True)
    raise ValueError('missing native refill passed the audit')


def compare(original, rebuilt):
    lock=read(original/'stable-signature.json')
    assert all(sha(original/name)==sha(rebuilt/name)==expected for name,expected in lock.items() if name.endswith('.json') or name.endswith('.gz'))
    names=('pack_cpu_ns','unpack_cpu_ns')
    scores=[read(path/'verified.json') for path in (original,rebuilt)]
    raw_times=[{name:score['resource_peaks'].pop(name) for name in names} for score in scores]
    canonical=json.dumps(scores[1],sort_keys=True,separators=(',',':')).encode()
    assert scores[0]==scores[1] and sha256(canonical).hexdigest()==lock['verified_without_cpu_timing']
    return dict(byte_exact_files=sorted(n for n in lock if n.endswith('.json') or n.endswith('.gz')),
                normalized_score=lock['verified_without_cpu_timing'],
                recorded_cpu_peaks=dict(zip(('handoff','cold'),raw_times,strict=True)))


if __name__ == '__main__':
    out,cond,parent,archive = map(Path,sys.argv[1:5])
    result=audit_physical(out,cond,parent,archive)
    if len(sys.argv)>5:
        result['comparison']=compare(Path(sys.argv[5]),out)
    print(json.dumps(result,sort_keys=True,indent=2))
