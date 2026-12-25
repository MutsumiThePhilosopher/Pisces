from lib import *
def state(p,d):
    with np.load(f's{p}_{d}.npz') as f:
        return tuple(torch.tensor(f[k]) for k in FIELDS)
def test():
    m=Frozen(weights(200000))
    w,x=sample(46300000,16)
    assert np.array_equal(w,np.load('words.npy'))
    rows=[];out={}
    for p in [0,32,8,16,24]:
        for d in sorted({0,1,2,4,8,16,24,32,32-p}):
            if d+p>32:break
            s=state(p,d)
            restored=[m.restore(dict(zip(FIELDS,[a[j:j+1].numpy() for a in s]))) for j in range(32)]
            s=tuple(torch.cat(parts) for parts in zip(*restored))
            z=ask(m,s,x[:,:2,:3])
            assert all(torch.equal(a,b) for a,b in zip(s,state(p,d)))
            out[f'p{p}_{d}']=z
            rows.append(dict(prefix=p,suffix=d,**score(z,x)))
            print(p,d,rows[-1]['exact'],flush=True)
    np.savez('position.npz',**out)
    save('position.csv',rows);meter()
if __name__=='__main__':test()
