from score import save
from fixed_eval import *
def fill(i,x):
    z=np.stack(data.history(46100000+i,'test','relation',9982)[0].events)
    available=sorted(set(range(8))-set(cycle(x)))
    perm=np.zeros((8,8),'f')
    perm[sorted(cycle(z)),available]=1
    for j in [9,17]:
        v=z[:,j:j+8]
        a=v.sum(1)
        v[:]=v@perm
        assert np.array_equal(a,v.sum(1))
    return z
@torch.no_grad()
def main():
    d=np.load('out2/a.npz')
    x,order,y=[d[k][:32] for k in ['x','order','labels']]
    gold=y[:,:,-1]
    change=gold[::2]!=gold[1::2]
    pad=np.stack([fill(i,t) for i,t in enumerate(x[::2])])
    rows=[];raw=dict(pad=pad)
    models={(k,s):get(k,s) for k in 'TU' for s in SEEDS}
    base={}
    for n in [18,100,1000,10000]:
        p=pad[:,:n-18].repeat(2,0)
        runs={'clean':x} if n==18 else dict(before=np.concatenate((p,x),1),after=np.concatenate((x,p),1),alone=p)
        for tag,z in runs.items():
            if tag!='alone':
                for t,o,lab in zip(z,order,y):assert np.array_equal(targets(t,o),lab)
            last=np.array([a[(a[:,0]+a[:,8])>0][-1,9:17].argmax() for a in z])
            nl=last[:,None]!=y[:,:,2]
            for key,m in models.items():
                k,s=key
                mem=m.encode(torch.from_numpy(z))
                saved=mem.clone()
                logits=m(mem,torch.tensor(queries(order)),4).numpy()
                assert torch.equal(saved,mem) and np.isfinite(logits).all()
                raw[f'{k}{s}_{n}_{tag}']=logits
                ok=logits.argmax(-1)==gold
                b=(ok[::2]&ok[1::2])[change]
                if n==18:
                    base[key]=b
                    np.testing.assert_allclose(logits,np.load(f'out2/a_{k}_{s}.npz')['4'][:32],atol=1e-5)
                if tag=='alone':assert not b.any()
                rows.append(dict(n=n,condition=tag,model=k,seed=s,changed=len(b),exact=ok.mean(),both=b.mean(),nonlast=ok[nl].mean(),initial=base[key].sum(),retained=(b&base[key]).sum()))
            print(n,tag,usage(),flush=True)
    np.savez_compressed('span.npz',**raw)
    save('span.csv',rows)
    print(usage())
if __name__=='__main__':main()
