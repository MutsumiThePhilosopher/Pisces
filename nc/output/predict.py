from train import *
def read_model(kind,seed):
    m=Predict(kind)
    with np.load(f'weights/{kind}_{seed}.npz') as a:m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
    return m.requires_grad_(False).eval()
def queries(n):
    with np.load('inputs.npz') as d:t=torch.tensor(d['q'][d['dev']])
    return torch.cat([t.repeat_interleave(2,0),torch.eye(2).repeat(len(t),1)],1)[None].expand(n,-1,-1)
def pair_indices(n):
    pairs=list(itertools.permutations(range(n),2))
    return np.array(pairs),np.array([pairs.index((b,a)) for a,b in pairs])
def decision(z):
    assert torch.isfinite(z).all()
    return torch.stack([a.argmax(-1) for a in z.split([2,10,10,10],-1)],-1).byte().numpy()
def variants(m,h,donor):
    states={str(k):m.advance(h,k) for k in [0,1,4,8,16]}
    mid=m.advance(h,2)
    assert torch.equal(states['4'],m.advance(mid.clone(),2))
    states.update(freeze=h,swap_h=m.advance(mid[donor],2),clear_h=m.advance(torch.zeros_like(mid),2),cut=torch.zeros_like(h),repeat=m.advance(h,4,True))
    return states
@torch.no_grad()
def evaluate(d,group,kind,seed):
    m=read_model(kind,seed)
    src=source(d,group,seed)
    pairs,donor=pair_indices(len(src))
    x=events(src,pairs)
    mem=m.encode(x)
    snap=mem.clone()
    clean=m.encode(events(source(d,group+'_clean',seed),pairs))
    idle=kind.endswith('idle')
    t=4 if kind.startswith(('ff','rec')) else 0
    banks={'swapM':mem[donor],'clearM':torch.zeros_like(mem),'anonymous':clean}
    if idle:
        states=variants(m,mem,donor) if kind=='recidle' else {'4':m.advance(mem,4)}
        for k,u in banks.items():states[k]=m.advance(u,t)
        if kind=='recidle':
            repeat=mem
            for _ in range(4):repeat=m.observe(repeat,x[:,1])
            states['reinput']=repeat
    q=queries(len(x))
    if idle:
        logits={k:m.read(m.combine(h,q)) for k,h in states.items()}
        if kind=='recidle':logits['cut_read']=m.read(torch.zeros_like(m.combine(mem,q)))
    else:
        h=m.combine(mem,q)
        states=variants(m,h,donor) if kind=='rec' else {str(t):m.advance(h,t)}
        if kind=='rec':
            repeat=h
            for _ in range(4):repeat=m.advance(m.combine(repeat.flatten(0,1),q.flatten(0,1)[:,None]).reshape_as(h),1)
            states['reinput']=repeat
        for k,u in banks.items():states[k]=m.advance(m.combine(u,q),t)
        logits={k:m.read(v) for k,v in states.items()}
    assert torch.equal(mem,snap)
    out={k:decision(z) for k,z in logits.items()}
    assert np.array_equal(out['swapM'],out[str(t)][donor])
    if kind.startswith('rec'):
        assert np.array_equal(out['freeze'],out['0'])
        assert np.array_equal(out['swap_h'],out['swapM'])
    out['sample']=logits[str(t)][0,0].numpy()
    np.savez_compressed(f'out/{group}_{kind}_{seed}.npz',**out)
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    d=np.load('inputs.npz')
    for group in ['base','equiv','novel']:
        for seed in seeds:
            for kind in arms:evaluate(d,group,kind,seed)
        print(group);meter()
