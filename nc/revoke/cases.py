from common_r import *
def make(seed,n):
    w,x=sample(seed,n)
    x=x[::2,:6].clone()
    rev=np.random.default_rng([seed,777]).permutation(n)%2
    pre=x[torch.arange(n)[:,None],np.stack([rev,1-rev],1)]
    def event(a,val=None,reset=False):
        v=torch.zeros(n,1,9,7)
        v[:,0,:3]=x[:,a,:3]
        if val is not None:v[:,0,3:6]=x[:,val,3:6]
        v[:,0,6,6]=float(reset)
        return v
    paths={'pre':(None,pre),'abs':('pre',event(2,reset=True))}
    for a in [0,1]:
        paths[f'r{a}']=('pre',event(a,reset=True))
        paths[f'z{a}']=('pre',event(a))
        paths[f'n{a}']=('pre',event(a,4))
        paths[f'w{a}']=(f'r{a}',event(a,4))
        paths[f'c{a}']=(f'z{a}',event(a,4))
        paths[f'f{a}']=(f'r{a}',event(1-a,4))
        paths[f'g{a}']=(f'n{1-a}',event(a,reset=True))
    # n0,n1 need to precede g
    paths={k:paths[k] for k in sorted(paths,key=lambda k:0 if k=='pre' else 1 if paths[k][0]=='pre' else 2)}
    return w,rev,paths
def questions(w,seed):
    q=((w[:,[0,2,4,6],None]>>np.arange(18))&1).astype('f')
    near=q[:,0].copy()
    rng=np.random.default_rng([seed,997])
    for i in range(len(q)):
        for bit in rng.permutation(18):
            v=q[i,0].copy();v[bit]=1-v[bit]
            if not (v==q[i]).all(-1).any():break
        near[i]=v
    return torch.tensor(np.concatenate([q,near[:,None]],1)),rng.random((len(w),5)).argsort(1)
def states(m,paths,blind=False):
    cache={}
    for k,(prior,t) in paths.items():
        s=cache[prior] if prior else None
        if blind:
            t=t.clone();t[:,:,6,6]=0
        rows=[]
        for j in range(0,len(t),32):
            sub=tuple(v[j:j+32] for v in s) if s else None
            rows.append(encode(m,t[j:j+32],sub))
        state=tuple(torch.cat(col) for col in zip(*rows))
        if k in ('pre','r0','r1','z0','z1','n0','n1'):cache[k]=state
        if blind and k in ['z0','z1']:assert all(torch.equal(a,b) for a,b in zip(state,cache['r'+k[1]]))
        yield k,state
@torch.no_grad()
def predictions(seed,n,readers,modes,dest):
    m=Frozen(weights(200000))
    w,rev,paths=make(seed,n)
    before=digest(m)
    out=dict(words=w,rev=rev)
    for mode in modes:
        for k,st in states(m,paths,mode=='blind'):
            snap=tuple(a.clone() for a in st)
            q,order=questions(w,seed)
            rows=torch.arange(n)[:,None]
            qs=q[rows,order]
            inv=order.argsort(1)
            ff=fast(st)
            if mode=='real':out[k+'_F']=ff.numpy()
            for name,reader in readers.items():
                if mode=='blind' and name.startswith('old'):continue
                z=reader(ff,qs)
                assert torch.isfinite(z).all()
                torch.testing.assert_close(z[:,:1],reader(ff,qs[:,:1]),atol=2e-5,rtol=1e-5)
                out[f'{mode}_{k}_{name}']=z[rows,inv].numpy()
            assert all(torch.equal(a,b) for a,b in zip(st,snap))
            if k in ('pre','r1','g1'):print(mode,k,flush=True);meter()
    assert digest(m)==before
    out['order']=order;out['q']=q.numpy()
    np.savez_compressed(here/dest,**out)
    meter()
def oldread():
    with np.load('bind_train.npz') as f:
        mu=torch.tensor(f['center']);proj=torch.tensor(f['proj'])
    bank={}
    for seed in (11,23,47):
        m,g=heads(seed)
        def read(ff,q,m=m,g=g):
            slots=((ff-mu)@proj).reshape(len(q),3,36)
            return torch.cat([m(slots,q)[0],g(m,slots,q).unsqueeze(-1)],-1)
        bank['old'+str(seed)]=read
    return bank
if __name__=='__main__':predictions(47700000,24,oldread(),['real'],'dev.npz')
