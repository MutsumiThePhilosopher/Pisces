from stats import *
import hashlib,json,gzip
from pathlib import Path
for prefix in ['','bind_','match_','update_','support_']:
    assert hashlib.sha256(Path(prefix+'reveal.json').read_bytes()).hexdigest()==Path(prefix.upper()+'COMMITMENT').read_text().strip()
print('5 precommitted seed releases PASS')
for path in Path('.').rglob('*.npz'):
    with np.load(path,allow_pickle=False) as f:
        for key in f.files:assert np.isfinite(f[key]).all(),(path,key)
print('finite',len(list(Path('.').rglob('*.npz'))))
for folder,n in [('reads',8),('bind_reads',6),('support_reads',8)]:
    files=list(Path(folder).glob('*.gz'))
    assert len(files)==n
    errors=[]
    for p in files:
        d=json.loads(gzip.decompress(p.read_bytes()))
        t=d['trace']
        assert t['query_after_seal'] and t['result']['reads']
        z=np.array(t['result']['logits'])
        np.testing.assert_array_equal(z,d['ref'])
        if 'batch' in d:
            assert np.array_equal(z>0,np.array(d['batch'])>0)
            errors.append(np.abs(z-d['batch']).max())
        else:
            assert (z[-1]>=0)==(d['batch_support']>=0)
            errors.append(d['batch_gap'])
    print(folder,n,'exact worker-local',sum(e<=1e-5 for e in errors),'batch tolerance',max(errors))
for kind in ('bind_eval','match'):
    d=np.load(kind+'.npz')
    vals=d['values']
    assert (vals[::2]!=vals[1::2]).any(-1).all()
    assert np.array_equal(d['order'][::2],d['order'][1::2])
    assert np.array_equal((vals[::2]@(2**np.arange(18))),d['words'][:,[1,3,5]])
    for seed in [11,23,47]:
        assert np.array_equal(d['base_read'+str(seed) if kind=='bind_eval' else 'pre3_'+str(seed)]>0,vals)
for file in ('support','update'):
    d=np.load(file+'.npz')
    w=d['words']
    g=d['gold']@(2**np.arange(18))
    q=d['keys' if file=='support' else 'questions']@(2**np.arange(18))
    for i,(a,b) in enumerate(d['layout']):
        row=w[(i%256)//2]
        assert g[i,0]==row[2*(a if i%2 else b)+1]
        assert g[i,1]==row[2*(3-a-b)+1]
        assert q[i,0]==row[2*b]
        assert all(k not in row[:6:2] for k in q[i,3:])
print('independent exact, query and revision labels PASS')
