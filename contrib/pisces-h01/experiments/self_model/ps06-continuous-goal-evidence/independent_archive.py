"""Replay selected endpoints and independently score all goal pairs and budgets."""
from collections import defaultdict
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

import ps06_continuous_goal_archive_core as experiment

TOLERANCES = ((.30, .85), (.065, .012))
FAMILIES = ('pendulum', 'mountain-car')
BASE = ('zero', 'three', 'fixed', 'one-refit', 'unfold')
LOSS = ('freeze', 'swap', 'clear')
ARMS = ('iterate', *BASE, *LOSS)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with gzip.open(path, 'rt') as file:
        yield from (json.loads(line) for line in file)


def physical_key(row, controls):
    return (row['family'], row['pair'], row['twin'], tuple(controls))


def terminal_score(family, question, endpoint):
    index = FAMILIES.index(family)
    distance = endpoint[0] - question[0]
    if index == 0:
        distance = (distance + np.pi) % (2 * np.pi) - np.pi
    position, velocity = TOLERANCES[index]
    penalty = max(abs(distance) / position, abs(endpoint[1] - question[1]) / velocity)
    return float(penalty <= 1.), penalty


def physical_replay(world, plan):
    import gymnasium as gym
    kind = int(world[0])
    env = gym.make(('Pendulum-v1','MountainCarContinuous-v0')[kind])
    try:
        env.reset(seed=0)
        raw = env.unwrapped
        if kind == 0:
            raw.l, raw.g, raw.m = 1., 2*world[3]/3, 6/world[4]
            action_scale, horizon = raw.max_torque, 48
        else:
            raw.power = world[3]
            assert np.isclose(world[4], .0025, rtol=0, atol=1e-15)
            action_scale, horizon = 1.,72
        raw.state = np.array(world[1:3],dtype=np.float64)
        trace = []
        for scale in plan:
            action = np.array([float(scale)*action_scale],dtype=np.float32)
            for _ in range(horizon//len(plan)):
                raw.step(action)
                trace.append((float(action[0]), tuple(float(s) for s in raw.state)))
        payload = json.dumps(trace,sort_keys=True,separators=(',',':')).encode()
        return list(trace[-1][1]),sha256(payload).hexdigest(),horizon
    finally:
        env.close()


def compare_native(folder, spec):
    fixtures = {(r['family'],r['pair']):r['worlds'] for r in rows(folder/'public-inputs.jsonl.gz')}
    facts = {}
    for row in rows(folder/'native-actions.jsonl.gz'):
        key = physical_key(row,row['plan'])
        assert key not in facts
        facts[key] = row
    official = read(folder/'verified.json')
    assert len(facts) == official['native_trajectories'] and sum(f['steps'] for f in facts.values()) == official['native_steps']
    chosen = [next(f for f in facts.values() if f['family']==world and f['pair']==p and f['twin']==t)
              for world in FAMILIES for p in (0,1) for t in (0,1)]
    for entry in chosen:
        fixture = fixtures[entry['family'],entry['pair']][entry['twin']]
        endpoint, checksum, steps = physical_replay(fixture,entry['plan'])
        assert (endpoint,checksum,steps) == (entry['endpoint'],entry['trace_sha256'],entry['steps'])
    seen = set()
    cells = defaultdict(dict)
    splits = {}
    for row in rows(folder/'predictions.jsonl.gz'):
        f,p,t,r,g,mode = (row[k] for k in ('family','pair','twin','replica','goal','mode'))
        key = (f,p,t,r,g,mode)
        assert key not in seen and set(row['plans'])==set(ARMS)
        seen.add(key)
        assert row['plans']['iterate']==row['plans']['unfold']
        splits[key]=row['plans']['iterate']
        by_arm={a:terminal_score(f,row['q'],facts[physical_key(row,plan)]['endpoint']) for a,plan in row['plans'].items()}
        cells[f,mode][p,t,r,g]=by_arm
    assert len(seen)==official['forecasts']==2304
    independently = {}
    for panel, fixed in cells.items():
        family,phase=panel
        size = spec['pairs_per_family']
        table=np.array([[[[[fixed[p,t,r,g][a] for a in ARMS] for g in (0,1)] for r in spec['replicas']]
                         for t in (0,1)] for p in range(size)])
        rates = {name:float(table[...,i,0].mean()) for i,name in enumerate(ARMS)}
        expected=official['panels'][f'{family}/{phase}']
        assert all(np.isclose(v,expected['rates'][n],rtol=0,atol=1e-12) for n,v in rates.items())
        index=np.random.default_rng(spec['bootstrap_seed']).integers(size,size=(spec['bootstrap_draws'],size))
        weights=np.asarray([np.bincount(i,minlength=size) for i in index],dtype=np.int64)
        verdict={}
        effects={}
        for i,name in enumerate(ARMS[1:],start=1):
            raw=table[...,0,:]-table[...,i,:]
            grouped=raw.mean(axis=(1,2,3))
            sample=(weights @ grouped)/size
            moment=np.array([grouped.mean(axis=0),*np.quantile(sample,[.025,.975],axis=0)])
            summary=expected['effects'][name]
            replica=raw[...,0].mean(axis=(0,1,3))
            assert np.allclose(moment[:,0],summary['behavior'],rtol=0,atol=1e-12)
            assert np.allclose(-moment[[0,2,1],1],summary['error_gain'],rtol=0,atol=1e-12)
            assert np.allclose(replica,summary['seeds'],rtol=0,atol=1e-12)
            passed=(moment[0,0]>=(spec['min_gain'] if name in BASE else 0)
                    and moment[1,0]>0 and min(replica)>0)
            verdict[name]='PASS' if passed else 'FAIL'
            effects[name]=moment[:,0].tolist()
        assert verdict==expected['gates']
        switched=sum(a!=splits[f,p,t,r,1,mode] for (f,p,t,r,g,mode),a in splits.items() if f==family and mode==phase and g==0)
        assert switched==expected['same_world_second_goal_changes_plan']
        independently[f'{family}/{phase}']=dict(rates=rates, effects=effects, gates=verdict,
                                                 same_world_goal_switches=switched)
    return independently,fixtures,splits,[{k:r[k] for k in ('family','pair','twin','steps','trace_sha256')} for r in chosen]


@contextmanager
def observed_rollouts():
    old=experiment.endpoints
    counts=[]
    def wrap(world, plan):
        counts.append(len(plan))
        return old(world,plan)
    experiment.endpoints=wrap
    try:
        yield counts
    finally:
        experiment.endpoints=old


def forensic_budget(folder, specs, fixtures, predictions):
    lock=read(folder/'budget-audit.json')
    formal=read(folder/'late-binding.json')
    checks=[]
    with observed_rollouts() as calls:
        for item in formal['proofs']:
            f,p=item['family'],item['pair']
            assert len(item['same_idle_sha256'])==64 and item['changes_action']
            world=np.array(fixtures[f,p]); r=specs['replicas'][0]
            calls.clear()
            roots=np.asarray([experiment.initial(w) for w in world]); assert calls==[19,19]
            for mode in ('ask','idle'):
                a=np.array(item['goals'][0]) if mode=='idle' else None
                if mode=='ask':
                    with gzip.open(folder/'predictions.jsonl.gz','rt') as src:
                        records=(json.loads(line) for line in src)
                        a=np.array(next(row['q'] for row in records if (row['family'],row['pair'],row['twin'],row['replica'],row['goal'],row['mode'])==(f,p,0,r,0,mode)))
                q=a if mode=='ask' else None
                measured={}
                for arm in ('iterate','fixed','one-refit','freeze','swap','clear','unfold'):
                    calls.clear()
                    archive=(experiment.exact_unfold(world,roots,r,q) if arm=='unfold' else
                             experiment.trajectory(world,roots,r,arm,experiment.ROUNDS,q))
                    measured[arm]=sum(calls)
                    assert measured[arm] == lock['recipient_rollouts_per_full_arm']+(lock['matched_donor_extra_rollouts'] if arm=='swap' else 0)
                    calls.clear()
                    action=experiment.read(world[0],archive[0],a)
                    assert not calls and len(action)==8
                    if mode=='idle' and arm in ('iterate','unfold'):
                        other=experiment.read(world[0],archive[0],np.array(item['goals'][1]))
                        assert not calls and action.tolist()==item['actions'][0] and other.tolist()==item['actions'][1]
                        assert item['actions']==[predictions[f,p,0,r,k,mode] for k in (0,1)]
                checks.append(dict(family=f,pair=p,timing=mode,rollouts=measured,late_read_rollouts=0))
    return checks


if __name__=='__main__':
    folder,protocol,gym_site=map(Path,sys.argv[1:]); sys.path.append(str(gym_site))
    spec=read(protocol)
    panels,fixtures,predictions,replay=compare_native(folder,spec)
    audit=forensic_budget(folder,spec,fixtures,predictions)
    print(json.dumps(dict(panels=panels,native_endpoints_replayed=replay,budget_rechecks=audit),indent=2,sort_keys=True))
