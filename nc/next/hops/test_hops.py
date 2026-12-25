from base import *
def restore(seed,mixed,phase,kind):
    net=Think(phase,kind)
    with np.load(f'weights/{seed}_{mixed}_{phase}_{kind}.npz') as a:net.load_state_dict({k:torch.tensor(a[k]) for k in net.state_dict()})
    return net.requires_grad_(False).eval()

def controls(net,m,h):
    j=torch.arange(len(m))^1
    z=torch.zeros_like(h)
    a=net.evolve(m,h,2)
    resume=torch.tensor(a.numpy().copy())
    steps={str(k):net.evolve(m,h,k) for k in (0,1,4,8,16)}
    assert torch.equal(steps['4'],net.evolve(m,resume,2,2))
    assert torch.equal(steps['4'],net.evolve(m,h,4,elapsed=16))
    steps.update(freeze=h,cut=z,zeroH=net.evolve(m,z,2,2),swapH=net.evolve(m,a[j],2,2),
                 swapM=net.evolve(m[j],a,2,2),zeroM=net.evolve(torch.zeros_like(m),a,2,2),
                 clear=net.evolve(torch.zeros_like(m),z,4),swap=steps['4'][j],repeat=net.evolve(m,h,4,repeat=h))
    return steps
def diagnostic(worlds,q,y):
    keep=[]
    for (h,t),qs in zip(worlds,q):
        k=[]
        last=next(a for a in h.events[::-1] if a[0] or a[8])
        for row in qs[1]:
            who=next(n for n in t.names if row[9+data.bucket(n)]==1)
            first=t.links[who];dest=t.links[first]
            k.append(len({who,first,dest})==3 and not last[9+data.bucket(dest)])
        keep.append(k)
    return np.array(keep)&(y[:,0]!=y[:,1]).numpy()
@torch.no_grad()
def test(seed,mixed):
    worlds=examples(14200000,512,'test')
    x=torch.tensor(np.array([h.events for h,t in worlds]))
    alt=x.clone()
    idx=(x[...,0]+x[...,8])>0
    alt[:,:,25:29]=torch.where(idx[...,None],x[:,:,25:29].roll(1,-1),x[:,:,25:29])
    obs=torch.stack([x,alt],1).flatten(0,1)
    base=source(seed)
    m=encode_history(base,obs)['h']
    orig=m.clone()
    rec=restore(seed,mixed,'idle','rec')
    ff=restore(seed,mixed,'idle','ff')
    a=controls(rec,m,m)
    rep=m
    for _ in range(4):rep=base.observe({'h':rep},obs[:,-1])['h']
    a['reinput']=rec.evolve(rep,rep,4)
    direct=ff.evolve(m,m,4)
    prior=base.advance({'h':m},4,4)['h']
    q,y=questions(worlds,15200000)
    mask=diagnostic(worlds,q,y)
    dose=q[:,0].clone()
    dose[:,:,33]*=2
    q=torch.cat([q.flatten(1,2),dose],1).repeat_interleave(2,0)
    y=torch.stack([y,(y+1)%4],1).flatten(0,1)
    raw={}
    for k,h in a.items():
        z=rec.fuse(h,q)
        raw['idle_'+k]=rec.head(torch.zeros_like(z) if k=='cut' else z)
    raw['idle_ff']=ff.head(ff.fuse(direct,q))
    rec=restore(seed,mixed,'query','rec')
    ff=restore(seed,mixed,'query','ff')
    h=rec.fuse(m,q)
    a=controls(rec,m,h)
    a['clear']=rec.evolve(torch.zeros_like(m),rec.fuse(torch.zeros_like(m),q),4)
    rep=h
    for _ in range(4):
        rep=rec.evolve(m,rec.input(torch.cat([rep,q],-1)).tanh(),1)
    a['reinput']=rep
    for k,h in a.items():raw['query_'+k]=rec.head(h)
    raw['query_ff']=ff(m,q,4)
    raw['shallow']=restore(seed,mixed,'query','shallow')(m,q,0)
    raw['original']=base.readout_tensor({'h':prior.repeat_interleave(12,0)},q.reshape(-1,41)).view(len(m),12,4)
    assert torch.equal(orig,m)
    assert all(z.isfinite().all() for z in raw.values())
    np.savez_compressed(f'out/{seed}_{mixed}.npz',**{k:z.numpy().reshape(len(m),3,4,4) for k,z in raw.items()})
    if seed==11 and mixed==0:np.savez_compressed('cases.npz',x=obs.numpy(),q=q.numpy(),y=y.numpy(),mask=mask)
    print(seed,mixed,mask.sum(),usage(),flush=True)
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    for seed in seeds:
        for mixed in [0,1]:test(seed,mixed)
