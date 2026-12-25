from common import *
from itertools import combinations
seeds=(11,23,47)
def load(k,read,seed):
    m=Bind(k,read)
    with np.load(f'weights/{k}_{read}_{seed}.npz') as a:
        m.load_state_dict({n:torch.tensor(a[n]) for n in m.state_dict()})
    return m.eval().requires_grad_(False)
def replay(x):
    values={};edges={};vi={};ei={}
    for j,row in enumerate(x):
        src=int(row[9:17].argmax())
        if row[0] or row[8]:
            values[src]=int(row[25:29].argmax());vi[src]=j
        elif row[1]:
            edges[src]=int(row[17:25].argmax());ei[src]=j
    assert len(values)==len(edges)==4
    return values,edges,vi,ei
def oracle(x,q):
    v,e,*_=replay(x)
    s=q[9:17].argmax()
    return v[e[e[s]]]
def counter(x,q,mode):
    v,e,vi,ei=replay(x)
    pos,col=(vi,slice(25,29)) if mode=='value' else (ei,slice(17,25))
    gold=oracle(x,q)
    for a,b in combinations(sorted(pos),2):
        y=x.copy()
        y[[pos[a],pos[b]],col]=x[[pos[b],pos[a]],col]
        if oracle(y,q)!=gold:
            assert np.array_equal(x.sum(0),y.sum(0))
            return y
    return None
def histories(start=16200000,qstart=17200000):
    w,x=make(512,start,'test')
    # Fixed paired worlds are constructed in the evaluator. No label in runtime.
    q,y=questions(w,qstart)
    q=q[:,1].numpy();y=y[:,1].numpy()
    x=x.numpy()
    assert all(oracle(u,t)==v for u,qs,ys in zip(x,q,y) for t,v in zip(qs,ys))
    yield 'original',x,q,y,np.arange(512)
    for name in ('value','edge'):
        a=[];b=[];labels=[];ids=[]
        for j,u in enumerate(x):
            other=counter(u,q[j,0],name)
            if other is None:continue
            ids.append(j)
            for z in [u,other]:
                a.append(z);b.append(q[j,:1]);labels.append([oracle(z,q[j,0])])
        yield name,np.stack(a),np.stack(b),np.array(labels),np.array(ids)
def reference(x):
    a=[]
    for rows in x:
        vals=[int(r[25:29].argmax()) for r in rows if r[0] or r[8]]
        a.append([vals[-1],np.bincount(vals,minlength=4).argmax()])
    return np.array(a)
def run(m,x,qs,paired):
    mem=m.encode(torch.tensor(x))
    fixed=mem.clone()
    q=torch.tensor(qs)
    ix=torch.arange(len(x))^1
    y={}
    if m.read=='rec':
        h=m.first(mem,m.start(q))
        mid=m.advance(mem,h,2)
        for k in (0,1,4,8,16):y[str(k)]=m.head(m.advance(mem,h,k))
        y['swapH']=m.head(m.advance(mem,mid[ix],2))
        y['swapM']=m.head(m.advance(mem[ix],mid,2))
        y['zeroH']=m.head(m.advance(mem,torch.zeros_like(mid),2))
        y['zeroM']=m.head(m.advance(torch.zeros_like(mem),mid,2))
        y['cut']=m.head(torch.zeros_like(h))
        y['freeze']=m.head(h)
        assert torch.equal(y['0'],y['freeze'])
    else:y['4']=m(mem,q,4)
    y['swap']=m(mem[ix],q,4)
    y['clear']=m(torch.zeros_like(mem),q,4)
    torch.testing.assert_close(y['4'][:,:1],m(mem,q[:,:1],4),rtol=1e-4,atol=1e-4)
    torch.testing.assert_close(y['4'].flip(1),m(mem,q.flip(1),4),rtol=1e-4,atol=1e-4)
    assert torch.equal(mem,fixed)
    if paired:torch.testing.assert_close(y['4'][ix],y['swap'],rtol=1e-4,atol=1e-4)
    return {k:t.numpy() for k,t in y.items()}
def arches():
    for k in ('delta','pool','gru'):
        for r in (['rec','ff','direct'] if k=='gru' else ['rec','ff']):yield k,r
def fingerprints(xs):
    return {__import__('hashlib').sha256(a.tobytes()).digest() for a in xs}
@torch.no_grad()
def evaluate():
    Path('out').mkdir(exist_ok=True)
    train=fingerprints(make(4096,12000000,'train')[1].numpy())
    prev=fingerprints(np.load('../hops/cases.npz')['x'])
    print('train distinct',len(train))
    for name,x,q,y,ids in histories():
        keys=fingerprints(x)
        assert not keys.intersection(train|prev)
        print(name,len(keys),len(ids),cost(),flush=True)
        np.savez_compressed('out/'+name+'.npz',x=x,q=q,y=y,ids=ids,baseline=reference(x))
        for kind,read in arches():
            for seed in seeds:
                net=load(kind,read,seed)
                scores=run(net,x,q,name!='original')
                assert all(np.isfinite(t).all() for t in scores.values())
                np.savez_compressed(f'out/{name}_{kind}_{read}_{seed}.npz',**scores)
        print(name,'done',cost(),flush=True)
if __name__=='__main__':evaluate()
