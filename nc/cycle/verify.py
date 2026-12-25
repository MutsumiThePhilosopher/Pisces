"""Independent archive consistency and inverse-index evaluator."""
import ast,csv,hashlib,json,gzip
from pathlib import Path
import numpy as np
def checksha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for p in Path('.').glob('*.py'):ast.parse(p.read_text())
for f,h in json.loads(Path('BASELINE_MANIFEST.json').read_text())['sha256'].items():
    assert checksha(f)==h,f
assert Path('COMMITMENT').read_text().strip()==checksha('reveal.json')
for p in Path('weights').glob('*.npz'):
    with np.load(p) as d:assert d['curve'].shape[0]==1536
assert len(list(Path('weights').glob('*.npz')))==21
for split in ['a','b']:
    d=np.load('out/'+split+'.npz')
    x=d['x'];order=d['order'];labels=d['labels']
    assert np.array_equal(x[::2,8:],x[1::2,8:])
    assert np.array_equal(x[::2].sum(1),x[1::2].sum(1))
    assert np.array_equal(order[::2],order[1::2])
    assert np.array_equal(x[:,:,:17][::2],x[:,:,:17][1::2])
    assert np.array_equal(x[:,:,25:][::2],x[:,:,25:][1::2])
    for i,rows in enumerate(x):
        def last(sub,flags,low,high):
            row=next(u for u in rows[::-1] if u[9+sub] and any(u[f] for f in flags))
            return row[low:high].argmax()
        def edge(s):return last(s,[1],17,25)
        def val(s):return last(s,[0,8],25,29)
        for p,s in enumerate(order[i]):
            a=edge(s);b=edge(a)
            assert labels[i,p].tolist()==[val(s),a,b,val(a),val(b)]
            loc=s;visited=set()
            for k in range(4):
                visited.add(loc)
                loc=next(u[17:25].argmax() for u in rows[4:8] if u[9+loc])
            assert len(visited)==4 and loc==s
    idx=labels[::2,:,-1]!=labels[1::2,:,-1]
    for tag in ['plain','h','mem','hff','stop','plainff','memff']:
        answers=[]
        for seed in [11,23,47]:
            with np.load(f'out/{split}_{tag}_{seed}.npz') as a:
                z=a['4'].argmax(-1)
                if 'swap' in a:np.testing.assert_allclose(a['swap'],a['4'][np.arange(len(x))^1],atol=1e-5,rtol=1e-5)
            ok=z==labels[:,:,-1]
            answers.append((ok[::2]&ok[1::2])[idx].mean())
        row=next(r for r in csv.DictReader(open('metrics.csv')) if r['model']==tag+'_4' and r['subset']=='changed' and r['split']==split and r['seed']=='mean')
        assert abs(float(row['both'])-np.mean(answers))<1e-10
    print(split,len(x),idx.sum(),'replay and both-correct PASS')
blocks=np.load('oss_inputs.npz')['blocks']
assert len(np.unique(blocks))==blocks.size
manifest=json.loads(Path('oss_source.json').read_text())
for b in blocks:
    names=np.array([[manifest['rows'][i][0] for i in row] for row in b])
    assert all(len(set(row))==1 for row in names) and all(len(set(row))==5 for row in names.T)
print('within/mixed block structure PASS')
assert len(list(Path('reads').glob('*.gz')))==12
for p in Path('reads').glob('*.gz'):
    obj=json.loads(gzip.decompress(p.read_bytes()));r=obj['trace']['result']
    assert obj['trace']['query_after_seal'] and r['reads']
    np.testing.assert_allclose(r['logits'],obj['ref'],atol=1e-5,rtol=0)
    assert np.argmax(r['logits'])==np.argmax(obj['batch'])
print('12 restored sessions PASS')
files=list(Path('.').rglob('*.npz'))
for f in files:
    with np.load(f,allow_pickle=False) as z:
        for key in z:assert np.isfinite(z[key]).all(),(f,key)
print('finite',len(files))
