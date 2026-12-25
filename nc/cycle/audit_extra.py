from score import save,SEEDS
import numpy as np,csv
from pathlib import Path
def rows(n):return list(csv.DictReader(open(n+'.csv')))
f=rows('fork')
for sp in 'ab':
    d=np.load('out2/'+sp+'.npz')
    g=d['labels'][:,:,-1]
    idx=np.arange(len(g))^1
    b=g!=g[idx]
    den=b[::2].sum(1)[np.random.default_rng(710).integers(512,size=(10000,512))].sum(1)
    print(sp,'resampled min denominator',den.min())
    assert den.min()>0
    with np.load('fork_'+sp+'.npz') as a:
        for r in f:
            if r['split']!=sp:continue
            k=r['model']+r['seed']+'_'
            y=a[k+r['swap']+'_'+r['tick']]
            assert float(r['donor'])==(y==g[idx])[b].mean()
            fr=a[k+'freeze_'+r['tick']]==g
            r['freeze_both']=(fr&fr[idx])[b].mean()
save('fork_freeze.csv',f)
with np.load('span.npz') as a:
    g=np.load('out2/a.npz')['labels'][:32,:,-1]
    b=g[::2]!=g[1::2]
    for r in rows('span'):
        y=a[r['model']+r['seed']+'_'+r['n']+'_'+r['condition']].argmax(-1)==g
        assert (y[::2]&y[1::2])[b].mean()==float(r['both'])
with np.load('native.npz') as a:
    w=a['words']
    assert all(len(set(t))==70 for t in w)
    val=np.stack([w[:,[1,3]],w[:,[3,1]]],1).reshape(32,2)
    for r in rows('native'):
        z=a[r['model']+'_'+r['condition']]
        assert np.isfinite(z).all()
        v=(z.reshape(32,2,18)>0)@(2**np.arange(18))
        y=v==val
        assert y.mean()==float(r['exact']) and (y[::2]&y[1::2]).mean()==float(r['both'])
print('fork, span, native decomposed scoring PASS')
with np.load('pad.npz') as a:
    w=a['words']
    assert all(len(set(t))==70 for t in w)
    val=np.stack([w[:,[1,3]],w[:,[3,1]]],1).reshape(32,2)
    for r in rows('pad'):
        z=a[r['model']+'_'+r['condition']]
        assert np.isfinite(z).all()
        v=(z.reshape(32,2,18)>0)@(2**np.arange(18))
        y=v==val
        assert y.mean()==float(r['exact']) and (y[::2]&y[1::2]).mean()==float(r['both'])
print('pad decomposed scoring PASS')
with np.load('density.npz') as a:
    w=a['words']
    assert all(len(set(t))==70 for t in w)
    val=np.stack([w[:,[1,3]],w[:,[3,1]]],1).reshape(32,2)
    for r in rows('density'):
        z=a[r['model']+'_'+r['condition']]
        assert np.isfinite(z).all()
        v=(z.reshape(32,2,18)>0)@(2**np.arange(18))
        y=v==val
        assert y.mean()==float(r['exact']) and (y[::2]&y[1::2]).mean()==float(r['both'])
print('density decomposed scoring PASS')
