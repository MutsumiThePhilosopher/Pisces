from train import *
from paired import make
from collections import Counter
seeds=(101,203,307)
arms='pre init wide delta gru lstm pool none'.split()
def load(k,seed):
    m=build(k)
    path=Path('models')/(k+str(seed)+'.npz')
    info=json.loads(path.with_suffix('.json').read_text())
    assert sha(path)==info['model']
    if k in arms[:2]: assert digest(m)==info['frozen_before']==info['frozen_after']
    with np.load(path) as a:m.load_state_dict({n:torch.tensor(a[n]) for n in a})
    return m.eval().requires_grad_(False)

def cases(seed,n,b,revision=False,gap=0):
    r=np.random.default_rng(seed)
    keys=r.random((b,16)).argsort(1)
    q=keys[:,:n]
    a=r.integers(4,size=q.shape)
    d=(a+r.integers(1,4,size=q.shape))%4
    if revision:
        i=np.column_stack([q,q[:,0]])
        v=np.stack([np.column_stack([a,d[:,0]]),np.column_stack([a,np.full(b,4)])],1)
    else:
        i=np.column_stack([q,np.take_along_axis(keys,r.integers(n,16,size=(b,gap)),axis=1)])
        x=r.integers(4,size=(b,gap))
        v=np.stack([np.column_stack([a,x]),np.column_stack([d,x])],1)
    return i.repeat(2,0),v.reshape(2*b,-1),q.repeat(2,0)

def datasets(phase):
    if phase=='confirm':
        p=Path('reveal.json')
        assert sha(p)==Path('COMMITMENT').read_text().strip()
        r=json.loads(p.read_text())
        yield 'primary',cases(r['seed_a'],4,512)
        i,v,q=cases(r['seed_b'],4,512,True)
        yield 'prefix',(i[:,:4],v[:,:4],q)
        yield 'revision',(i,v,q)
    else:
        for n in [1,2,4,8]:yield 'k'+str(n),cases(8100+n,n,64)
        for g in [4,8,16,32]:yield 'gap'+str(g),cases(8104,4,64,gap=g)
        for z in (0,1):
            i,v,h,_=make(93001+z,z,64)
            yield 'old'+str(z),(i,v,h.repeat(2,0))
        yield 'long',cases(8204,4,8,gap=996)

def gold(i,v,q):
    t=replay(i,v)
    assert np.array_equal(t,target(i,v).numpy())
    return np.take_along_axis(t,q,axis=1)

@torch.no_grad()
def predict(m,i,v,q):
    out=[]
    for j in range(0,len(i),32):
        sl=slice(j,j+32)
        s=m.encode(features(i[sl],v[sl]))
        out.append(m.answer(s,features(q[sl])).numpy())
    return np.concatenate(out)

def checks():
    seen=set()
    counts=Counter()
    for seed in (*seeds,None):
        r=np.random.default_rng(seed+123000 if seed else 6311)
        for _ in range(384 if seed else 1):
            i,v=sample(r,8 if seed else 32)
            _,y=ask(r,i,v)
            if seed:counts.update(y.flatten().tolist())
            seen.update(w.tobytes() for w in np.stack([i,v],2))
    for _,(i,v,q) in datasets('dev'):
        seen.update(w.tobytes() for w in np.stack([i,v],2))
    for name,(i,v,q) in datasets('confirm'):
        rows=[w.tobytes() for w in np.stack([i,v],2)]
        print(name,'overlap',sum(x in seen for x in rows),'unique',len(set(rows)),flush=True)
        seen.update(rows)
    return counts.most_common(1)[0][0]

if __name__=='__main__':
    phase=sys.argv[1]
    root=Path(phase)
    root.mkdir(exist_ok=True)
    for k in sys.argv[2:]:
        if k=='truth':
            majority=checks() if phase=='confirm' else 4
            for name,(i,v,q) in datasets(phase):
                np.savez_compressed(root/(name+'.npz'),i=i,v=v,q=q,gold=gold(i,v,q),last=np.broadcast_to(v[:, -1:],q.shape),recent=gold(i[:,-4:],v[:,-4:],q),majority=np.full_like(q,majority))
            continue
        for seed in seeds:
            m=load(k,seed)
            for name,rows in datasets(phase):
                z=predict(m,*rows)
                assert np.isfinite(z).all()
                np.savez_compressed(root/(k+str(seed)+name+'.npz'),z=z)
            print(k,seed,cost(),flush=True)
