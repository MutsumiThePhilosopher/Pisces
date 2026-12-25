from fit import *
def test_questions(x,l,p):
    idx=torch.arange(len(x))
    keys=x[:,:,:3,:6].reshape(len(x),34,18)
    val=x[:,:,3:6,:6].reshape(len(x),34,18)
    a,b=l.T
    j=3-a-b
    q=torch.stack([keys[idx,b],keys[idx,j]],1)
    gold=torch.stack([val[idx,b],val[idx,j],val[:,3],val[idx,a]],1)
    nr=(q[:,:,None]-torch.eye(18)).abs().flatten(1,2)
    allkeys=keys[:,:3+p]
    mask=~(nr[:,:,None]==allkeys[:,None]).all(-1).any(-1)
    # deterministic independent disjoint word, no history-count sentinel
    r=np.random.default_rng(47100000)
    easy=[]
    for u in allkeys[::2]:
        while True:
            v=torch.tensor(r.integers(2,size=18),dtype=torch.float32)
            if not (v==u).all(-1).any():break
        easy.extend([v,v])
    tasks=torch.cat([q,keys[:,3:4],torch.stack(easy)[:,None],nr],1)
    assert torch.equal(tasks[::2],tasks[1::2])
    return tasks,gold,mask
@torch.no_grad()
def main():
    assert sha(out/'reveal.json')==(out/'COMMITMENT').read_text().strip()
    w,x,l=prepare(json.loads((out/'reveal.json').read_text())['seed'],64,True)
    for path in [out/'fit.npz','bind_train.npz','support.npz','update.npz','update_train.npz','bind_eval.npz','match.npz']:
        assert not set(map(tuple,w[:,:6]))&set(map(tuple,np.load(path)['words'][:,:6]))
    heads=[]
    for seed in (11,23,47):
        m=Presence('local')
        with np.load(f'local{seed}.npz') as a:m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
        heads.append((seed,previous(seed),m))
    with np.load('bind_train.npz') as a:orig=[torch.tensor(a[k]) for k in ['center','proj']]
    with np.load(out/'fit.npz') as a:
        ctrl,mix=[[torch.tensor(a[n+'_'+k]) for k in ['mu','proj']] for n in ('control','mixed')]
    for p in [0,1,3,8,31]:
        t=torch.cat([x[:,3:3+p],x[:,:3]],1)
        f=extract('pre',t)
        q,y,mask=test_questions(x,l,p)
        raw=dict(words=w,layout=l,gold=y.numpy(),mask=mask.numpy(),q=q.numpy())
        def project(pair):return ((f-pair[0])@pair[1]).reshape(-1,3,36)
        a,c,b=map(project,[orig,ctrl,mix])
        order=np.random.default_rng([p,422]).random((64,q.shape[1])).argsort(1).repeat(2,0)
        idx=torch.arange(len(q))[:,None]
        qs=q[idx,order]
        inv=order.argsort(1)
        for k,h in [('orig',a),('control',c),('keys',torch.cat([b[:,:,:18],a[:,:,18:]],2)),('values',torch.cat([a[:,:,:18],b[:,:,18:]],2)),('both',b),('ctrl_keys',torch.cat([c[:,:,:18],a[:,:,18:]],2))]:
            raw[k]=h.numpy()
            if k=='keys':assert torch.equal(h[:,:,18:],a[:,:,18:])
            if k=='values':assert torch.equal(h[:,:,:18],a[:,:,:18])
            for seed,base,m in heads:
                z=base(h,qs)[0][idx,inv]
                s=m(base,h,qs)[idx,inv]
                assert torch.isfinite(z).all() and torch.isfinite(s).all()
                torch.testing.assert_close(z[:,:1],base(h,q[:,:1])[0],atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(s[:,:1],m(base,h,q[:,:1]),atol=1e-5,rtol=1e-5)
                raw[k+str(seed)]=z[:,:3].numpy()
                raw[k+str(seed)+'s']=s.numpy()
        raw['order']=order
        np.savez_compressed(out/f'p{p}.npz',**raw)
        meter()
if __name__=='__main__':main()
