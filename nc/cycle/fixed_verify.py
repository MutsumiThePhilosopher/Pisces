import json,gzip,hashlib,csv
from pathlib import Path
import numpy as np
assert hashlib.sha256(Path('second.json').read_bytes()).hexdigest()==Path('SECOND_COMMITMENT').read_text().strip()
hashes={}
for path in ['fixed1.log','fixed2.log']:
    for line in Path(path).read_text().splitlines():
        if ' initial ' in line:
            arm,s,_,h=line.split()
            hashes.setdefault(s,{})[arm]=h
assert len(hashes)==3 and all(len(v)==4 and len(set(v.values()))==1 for v in hashes.values())
print('initialization hashes',hashes)
for seed in [11,23,47]:
    for name in ['T','U','V','Z']:
        with np.load(f'fixed/{name}{seed}.npz') as f:
            k=f['curve'][:,0]
            assert len(k)==1536
            if name=='V':assert np.array_equal(k,np.load(f'weights/h{seed}.npz')['curve'][:,0])
            else:assert np.all(k==(0 if name=='Z' else 4))
print('training schedules PASS')
for s in ['a','b']:
    d=np.load(f'out2/{s}.npz')
    x=d['x']
    assert np.array_equal(x[::2].sum(1),x[1::2].sum(1))
    assert np.array_equal(x[::2,8:],x[1::2,8:])
    gold=d['labels'][:,:,-1]
    for i,rows in enumerate(x):
        adj={};val={}
        for row in rows[::-1]:
            src=row[9:17].argmax()
            if row[1]:adj.setdefault(src,row[17:25].argmax())
            else:val.setdefault(src,row[25:29].argmax())
        init={a[9:17].argmax():a[17:25].argmax() for a in rows[4:8]}
        for p,a in enumerate(d['order'][i]):
            assert val[adj[adj[a]]]==gold[i,p]
            assert len({a,init[a],init[init[a]],init[init[init[a]]]})==4
            assert init[init[init[init[a]]]]==a
    diff=gold[::2]!=gold[1::2]
    for name in ['U','T','V','H','Z','old']:
        b=[]
        for seed in (11,23,47):
            d=np.load(f'out2/{s}_{name}_{seed}.npz')
            if name=='Z':np.testing.assert_array_equal(d['4'],d['0'])
            else:np.testing.assert_allclose(d['4'][np.arange(len(x))^1],d['swap'],rtol=1e-5,atol=1e-5)
            ok=d['4'].argmax(-1)==gold
            b.append((ok[::2]&ok[1::2])[diff].mean())
        tag=name+('_0' if name=='Z' else '_4')
        p=next(r for r in csv.DictReader(open('fixed_metrics.csv')) if r['model']==tag and r['split']==s and r['subset']=='changed' and r['seed']=='mean')
        assert abs(np.mean(b)-float(p['both']))<1e-10
    print(s,'source, replay, paired claims PASS',diff.sum())
traces=list(Path('reads2').glob('*.gz'))
assert len(traces)==24
for file in traces:
    d=json.loads(gzip.decompress(file.read_bytes()))
    z=d['trace']['result']['logits']
    assert d['trace']['query_after_seal'] and d['trace']['result']['reads']
    np.testing.assert_allclose(z,d['ref'],atol=1e-5,rtol=0)
    assert np.argmax(z)==np.argmax(d['batch'])
print('24 restoration checks PASS')
