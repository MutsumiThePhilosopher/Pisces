import csv,gzip,hashlib,json,itertools
import numpy as np
from pathlib import Path
def save(name,rows):
    with open(name,'w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
for key in ['','R4']:
    assert hashlib.sha256(Path(key+'reveal.json').read_bytes()).hexdigest()==Path(key+'COMMITMENT').read_text().strip()
def canonical(t):
    return {tuple(sorted((tuple(row[:2]),tuple(row[2:4])))) for row in t}
t=np.load('train_inputs.npz')
assert not (t['words'][:,10]==(t['query'][:,4]@(2**np.arange(18)))).any()
print('mixed counts',*[np.bincount(t['kind'][i::2]) for i in [0,1]])
ev=t['events']
words=(ev[:,:,:6,:6].reshape(-1,3,2,18)@(2**np.arange(18))).astype(int)
seen=canonical(t['words'])
for i,j in itertools.combinations(range(3),2):
    seen.update(canonical(words[:,[i,j]].reshape(-1,4)))
for name in ('dev','test','transfer'):
    a=np.load(name+'.npz')
    w=a['words']
    assert not (w[:,[1,3,9,11]]==0).any()
    assert not seen&canonical(w)
    seen.update(canonical(w))
    assert ((a['q'][:,0]!=a['q'][:,4]).sum(1)==1).all()
    print(name,'prefix disjoint and nonzero',len(w))
r=[]
for p in sorted(Path('reads').glob('*.gz')):
    d=json.load(gzip.open(p))
    z=np.array(d['trace']['result']['logits'])
    assert np.array_equal(z,d['ref'])
    b=np.array(d['batch'])
    assert (z[18]>=0)==(b[18]>=0) and np.array_equal(z[:18]>0,b[:18]>0)
    r.append(abs(z-b).max())
assert len(r)==12
print('worker',max(r),sum(x>1e-5 for x in r))
a=np.load('test.npz');p=np.load('paths.npz')
for branch in [s+j for s in 'wcfg' for j in '01']:
    for seed in ['11','23','47']:
        assert np.array_equal(p[branch+'_000_'+seed][:,:,18]>=0,a['real_'+branch+'_visible'+seed][:,:2,18]>=0)
rows=list(csv.DictReader(open('paths.csv')))
data=[]
for k in 'wcfg':
    for pos in '01':
        for effect in ['K','V','O','KV','KO','VO','KVO']:
            sub=[row for row in rows if row['stage']==k and row['reset_pos']==pos]
            def value(metric):
                def sign(row):return np.prod([2*int(row['exchange'][1+'KVO'.index(c)])-1 for c in effect])
                return 2**len(effect)*np.mean([float(row[metric])*sign(row) for row in sub])
            data.append(dict(stage=k,pos=pos,effect=effect,**{x:value(x) for x in list(sub[0])[5:]}))
save('factorial.csv',data)
a=np.load('transfer.npz')
data=[]
for row in csv.DictReader(open('transfer.csv')):
    name=row['model']
    for k in 'fg':
        d=np.stack([a[name+'_'+k+str(j)] for j in [0,1]],1)
        row[k+'same']=np.mean((d[:,0,0]==-1)&(d[:,1,0]==a['words'][:,9]))/2+np.mean((d[:,1,1]==-1)&(d[:,0,1]==a['words'][:,9]))/2
    data.append(row)
save('transfer_checked.csv',data)
for group in ('visible','four','mixed','K','V','op'):
    print(group,*[round(np.mean([float(row[k]) for row in data if row['model'].startswith(group)]),5) for k in ('w','wother','wjoint','rz','stable','near','fsame','gsame')])
assert len(rows)==4*2*2*8*3
assert len({tuple(row.values())[:5] for row in rows})==len(rows)
rng=np.random.default_rng(48200000)
train=np.stack([rng.choice(2**18,70,replace=False)[:68] for i in range(1024)])
other=np.load('nuisance.npz')
fixed=np.load('corrected.npz')
for test in (a['words'],other['words']):
    assert not canonical(train)&canonical(test)
assert np.array_equal(fixed['words'],other['words'])
for k in ('reset','zero'):
    for name in ('different','matched'):
        key=k+'_'+name
        z=fixed[key]
        assert np.array_equal(z[:,0],other[key][:,0])
        y=(fixed['words'][:,[1,11]].T[:,:,None]>>np.arange(18))&1
        hit=((z>0)==y[:,None]).all(-1).all(0).mean(1)
        row=next(r for r in csv.DictReader(open('corrected.csv')) if r['stage']==k and r['projection']==name)
        assert np.array_equal(hit,[float(row['paired']),float(row['alternate'])])
        print(k,name,'original and corrected alternate',hit)
