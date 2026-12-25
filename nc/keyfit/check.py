import hashlib,numpy as np
from pathlib import Path
assert hashlib.sha256(Path('reveal.json').read_bytes()).hexdigest()==Path('COMMITMENT').read_text().strip()
for p in [0,1,3,8,31]:
    d=np.load(f'p{p}.npz')
    assert all(np.isfinite(d[k]).all() for k in d)
    def asword(x):return x@(2**np.arange(18))
    keys=asword(d['q'])
    vals=asword(d['gold'])
    w=d['words']
    assert np.array_equal(keys[::2],keys[1::2])
    assert np.array_equal(d['orig'][:,:,:18],d['values'][:,:,:18])
    assert np.array_equal(d['orig'][:,:,18:],d['keys'][:,:,18:])
    assert np.array_equal(d['both'][:,:,:18],d['keys'][:,:,:18])
    assert np.array_equal(d['both'][:,:,18:],d['values'][:,:,18:])
    for i,(a,b) in enumerate(d['layout']):
        v=w[i//2]
        assert vals[i,0]==v[2*(a if i%2 else b)+1]
        assert vals[i,1]==v[2*(3-a-b)+1]
        assert vals[i,2]==v[7] and keys[i,2]==v[6]
        assert keys[i,0]==v[2*b] and keys[i,1]==v[2*(3-a-b)]
        seen=set(v[6:6+2*p:2])|set(keys[i,:2])
        assert keys[i,3] not in seen
        assert np.array_equal(d['mask'][i],[k not in seen for k in keys[i,4:]])
    print(p,'worlds, labels, untouched components PASS')
