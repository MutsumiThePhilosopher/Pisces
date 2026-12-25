from fit import *
from sources import projects
seeds=(11,23,47)
kinds='delta random none pool gru rec ff'.split()
def models():
    for k in kinds:
        for phase in (['query','idle'] if k in ('rec','ff') else ['query']):
            yield k,phase
def retrieve(kind,phase,seed):
    m=Local('delta' if kind=='random' else kind,phase)
    with np.load(f'weights/{kind}_{phase}_{seed}.npz') as f:
        m.load_state_dict({k:torch.tensor(f[k]) for k in f if k!='curve'})
    with np.load(f'weights/encoder{seed}.npz') as f:
        w=torch.tensor(f['random' if kind=='random' else 'w'])
    return m.eval().requires_grad_(False),w
def worlds():
    r=np.random.default_rng(70164)
    for name in projects[1:]:
        with np.load(name+'.npz') as f:x=torch.tensor(f['x'])
        n=len(x)//5
        groups=r.permutation(len(x))[:5*n].reshape(n,5)
        ids=np.stack([np.roll(groups,-i,axis=1) for i in range(5)],1).reshape(-1,5)
        donor=np.roll(np.arange(5*n).reshape(n,5),-1,axis=1).flatten()
        yield name,groups,ids,donor,x[ids[:,:4]]
def reveal(name,groups,ids,seed):
    r=np.random.default_rng(seed)
    qi=np.take_along_axis(groups,r.random(groups.shape).argsort(1),1).repeat(5,0)
    y=(qi[:,:,None]==ids[:,None,:]).argmax(-1)
    assert np.all(np.sort(y)==np.arange(5))
    with np.load(name+'.npz') as f:q=torch.tensor(f['q'][qi])
    return q,qi,y
def rolltest(m,h):
    step=m.advance(h,2,2)
    resumed=torch.tensor(step.numpy().copy())
    full=m.advance(h,4,4)
    assert torch.equal(full,m.advance(resumed,2,2))
    assert torch.equal(full,m.advance(h,4,16))
    assert torch.equal(h,m.advance(h,0,4))
def variants(m,h,donor,repeat_last):
    rolltest(m,h)
    z=torch.zeros_like(h)
    mid=m.advance(h,2,2)
    return {**{str(t):m.advance(h,t,4) for t in [0,1,4,8,16]},
        'freeze':h,'clear_h':m.advance(z,2,2),'swap_h':m.advance(mid[donor],2,2),
        'cut':z,'repeat':m.advance(h,4,4,True),'reinput':repeat_last}
@torch.no_grad()
def score(name,groups,ids,donor,raw,seed,k,phase):
    m,w=retrieve(k,phase,seed)
    x=project(raw,w)
    mem=m.encode(x)
    before=mem.clone()
    state={}
    if phase=='idle':
        if k=='rec':
            # replay last observation in the last slot, same learned delta update
            s=mem
            key=F.normalize(m.key(torch.eye(4)))[-1]
            value=m.val(x[:,-1]);g=m.gate(x[:,-1]).sigmoid()
            for _ in range(4):s=s+key[None,:,None]*((value-(s*key[None,:,None]).sum(1))*g)[:,None,:]
            state=variants(m,mem,donor,s)
        else:state['4']=m.advance(mem,4,4)
        state['zeroM']=m.advance(torch.zeros_like(mem),4,4)
        state['swapM']=m.advance(mem[donor],4,4)
    rawq,qi,y=reveal(name,groups,ids,84365)
    q=project(rawq,w)
    if phase=='idle':
        outputs={n:m.read(m.combine(h,q)) for n,h in state.items()}
        if k=='rec':outputs['cut']=m.read(torch.zeros_like(m.combine(mem,q)))
    else:
        t=4 if k in ['ff','rec'] else 0
        if k=='rec':
            h=m.combine(mem,q)
            rep=h
            for _ in range(4):
                rep=m.advance(m.combine(rep.flatten(0,1),q.flatten(0,1)[:,None]).reshape_as(h),1,1)
            outputs={n:m.read(a) for n,a in variants(m,h,donor,rep).items()}
        else:outputs={str(t):m(mem,q,t)}
        outputs.update(zeroM=m(torch.zeros_like(mem),q,t),swapM=m(mem[donor],q,t))
    if k=='delta':
        outputs['raw']=torch.cat([rawq@raw.transpose(1,2),torch.zeros(len(raw),5,1)],-1)
        outputs['cos']=torch.cat([q@x.transpose(1,2),torch.zeros(len(x),5,1)],-1)
    assert torch.equal(mem,before)
    p=Path('out')/f'{name}_{seed}_{k}_{phase}.npz'
    np.savez_compressed(p,**{n:v.numpy() for n,v in outputs.items()})
    return qi,y
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    for name,groups,ids,donor,x in worlds():
        for k,ph in models():
            for seed in seeds:
                qi,y=score(name,groups,ids,donor,x,seed,k,ph)
        assert (y!=y[donor]).all()
        np.savez_compressed(f'out/{name}.npz',ids=ids,donor=donor,q=qi,y=y)
        print(name,len(groups),cost(),flush=True)
