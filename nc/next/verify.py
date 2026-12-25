import ast,hashlib,gzip,csv,json,numpy as np
from pathlib import Path
count=0
for path in Path('.').rglob('*.py'):ast.parse(path.read_text())
for path in Path('.').rglob('*.npz'):
    with np.load(path,allow_pickle=False) as a:
        for k in a:
            if np.issubdtype(a[k].dtype,np.number):assert np.isfinite(a[k]).all(),(path,k)
    count+=1
print('finite npz',count)
for parent,n in [('weights',30),('hops/weights',30),('binding/weights',21)]:
    assert len(list(Path(parent).glob('*.npz')))==n
for parent,n in [('reads',18),('binding/reads',6)]:
    cases=list(Path(parent).glob('*.gz'))
    assert len(cases)==n
    for p in cases:
        a=json.loads(gzip.decompress(p.read_bytes()))
        trace=a['trace']
        assert trace['query_after_seal']
        ref=a['ref'] if 'ref' in a else a['batch']
        np.testing.assert_allclose(ref,trace['result']['logits'],atol=1e-5,rtol=0)
        assert np.argmax(ref)==np.argmax(trace['result']['logits'])
        assert trace['result']['reads']
print('24 P0 checks')
for folder in ['binding/out','binding/aux']:
    for case in ['value','edge']:
        w=np.load(f'{folder}/{case}.npz')
        x=w['x'];q=w['q'];g=w['y']
        assert (np.sum(np.any(x[::2]!=x[1::2],-1),-1)==2).all()
        assert np.array_equal(x[::2].sum(1),x[1::2].sum(1)) and np.array_equal(q[::2],q[1::2])
        assert (g[::2]!=g[1::2]).all()
        for stream,query,gold in zip(x,q[:,0],g[:,0]):
            def last(index,flag,low,high):
                for r in stream[::-1]:
                    if r[9+index] and any(r[f] for f in flag):return r[low:high].argmax()
                raise ValueError('missing')
            a=query[9:17].argmax()
            b=last(a,[1],17,25);c=last(b,[1],17,25)
            assert last(c,[0,8],25,29)==gold
        print(folder,case,len(g)//2)
for path in ['metrics.csv','hops/scores.csv','binding/metrics.csv','binding/aux/metrics.csv']:
    with open(path) as f:print(path,len(list(csv.DictReader(f))))
for seed in [11,23,47]:
    w=np.load('binding/aux/edge'+str(seed)+'.npz')
    assert w['curve'].shape==(1536,69)
    assert not set(w.files).intersection(['y','gold','q'])
print('PASS')
