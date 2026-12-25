from predict import *
@torch.no_grad()
def compute(m,x):
    ix=torch.arange(len(x))^2
    by={}
    for u in x.split(32):
        st=advance(m,m.init(32),u[:,:2],False)
        swap=st[2][torch.arange(len(u))^2]
        for arm in ('10','11'):
            s=(*st[:2],swap,*st[3:])
            for j,k in [(2,5),(5,10)]:
                s=advance(m,s,u[:,j:k],arm=='10')
                if arm=='10':assert torch.equal(s[2],swap)
                by.setdefault((arm,k-2),[]).append(s)
    out={}
    for (arm,d),batch in by.items():
        s=tuple(torch.cat(col) for col in zip(*batch))
        q=x[:,:2,:3]
        with np.load('fit'+arm+'.npz') as f,np.load('pred'+arm+'.npz') as ref:
            for key,v in features(s).items():
                z=score(v,f[key+str(d)])[:,0]
                out[arm+key+str(d)]=z
                if key=='B' and arm=='10':
                    np.testing.assert_allclose(z,ref['B'+str(d)][ix],rtol=0,atol=1e-5)
        out[arm+'native'+str(d)]=queries(m,s,q)
        meter()
    return out
if __name__=='__main__':
    with np.load('inputs.npz') as f:x=torch.from_numpy(f['events'])
    assert torch.equal(x[:,2:],x[torch.arange(len(x))^2,2:])
    np.savez_compressed('path.npz',**compute(Frozen(weights(200000)),x))
    meter()
