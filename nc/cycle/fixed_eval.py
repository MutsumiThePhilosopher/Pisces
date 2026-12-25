from evaluate import *
from fixed import duplicate
def get(k,seed):
    if k=='H':return getmodel('h',seed)
    if k=='old':return getmodel('hff',seed)
    m=duplicate(network('h',seed),k)
    with np.load(f'fixed/{k}{seed}.npz') as a:m.load_state_dict({n:torch.tensor(a[n]) for n in m.state_dict()})
    return m.eval().requires_grad_(False)
def inference(m,k,x,order):
    scores={}
    for j in range(0,len(x),128):
        mem=m.encode(torch.tensor(x[j:j+128]))
        saved=mem.clone()
        q=torch.tensor(queries(order[j:j+128]))
        r=m.start(q)
        h0=m.first(mem,r)
        ix=torch.arange(len(mem))^1
        def add(name,h):scores.setdefault(name,[]).append(m.head(h).numpy())
        add('0',h0)
        if k=='Z':
            # Alias for uniform code only; the zero-only control never uses extra steps.
            add('4',h0)
            continue
        a=m.advance(mem,h0,2)
        h4=m.advance(mem,a,2,2)
        add('4',h4)
        add('1',m.advance(mem,h0,1))
        if k in ('V','H'):
            for n in (8,16):add(str(n),m.advance(mem,h0,n))
        add('swapH',m.advance(mem,a[ix],2,2))
        add('swapM',m.advance(mem[ix],a,2,2))
        add('zeroH',m.advance(mem,torch.zeros_like(a),2,2))
        add('zeroM',m.advance(torch.zeros_like(mem),a,2,2))
        add('cut',torch.zeros_like(a))
        add('swap',m.advance(mem[ix],m.first(mem[ix],r),4))
        add('clear',m.advance(torch.zeros_like(mem),m.first(torch.zeros_like(mem),r),4))
        locked=rep=h0
        for i in range(4):
            block=m.nexts[i if m.read=='ff' else 0]
            addr=F.normalize(block.address(h0),dim=-1)
            locked=locked+block.fuse(torch.cat([locked,addr@mem],-1)).tanh()
            rep=block(mem,rep+r)
        add('static_address',locked)
        add('repeat',rep)
        np.testing.assert_allclose(scores['swap'][-1],scores['4'][-1][ix],atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(m(mem,q,4).flip(1),m(mem,q.flip(1),4),atol=1e-5,rtol=1e-5)
        assert torch.equal(mem,saved)
    return {key:np.concatenate(z) for key,z in scores.items()}
@torch.no_grad()
def run():
    assert sha('second.json')==Path('SECOND_COMMITMENT').read_text().strip()
    regs=json.loads(Path('second.json').read_text())
    seen=old()
    for s in ('a','b'):
        seen.update(digest_rows(np.load('out/'+s+'.npz')['x']))
    Path('out2').mkdir(exist_ok=True)
    for split,length in [('a',18),('b',32)]:
        x,order,labels=paired(regs['seed_'+split],length=length)
        keys=digest_rows(x)
        print(split,len(keys),'overlap',len(keys&seen),usage(),flush=True)
        seen.update(keys)
        np.savez_compressed('out2/'+split+'.npz',x=x,order=order,labels=labels,**strata(x,order,labels))
        for k in ['T','U','H','V','Z','old']:
            for seed in SEEDS:
                z=inference(get(k,seed),k,x,order)
                assert all(np.isfinite(t).all() for t in z.values())
                np.savez_compressed(f'out2/{split}_{k}_{seed}.npz',**z)
            print(k,usage(),flush=True)
if __name__=='__main__':run()
