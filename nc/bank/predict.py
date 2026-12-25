from experiment import *
def queries(m,s,q):
    out=[]
    for j in range(0,len(q),32):
        t=tuple(v[j:j+32] for v in s)
        out.append(ask(m,t,q[j:j+32]))
    return np.concatenate(out)
def restore(m,s):
    snapshots=[m.restore(dict(zip(FIELDS,[a[i:i+1].numpy() for a in s]))) for i in range(len(s[0]))]
    copy=tuple(torch.cat(cols) for cols in zip(*snapshots))
    assert all(torch.equal(a,b) for a,b in zip(s,copy))
    return copy
@torch.no_grad()
def main():
    assert sha('reveal.json')==Path('COMMITMENT').read_text().strip()
    seed=json.loads(Path('reveal.json').read_text())['seed']
    w,x=worlds(seed,64)
    assert not set(map(tuple,w[:,:4]))&set(map(tuple,np.load('train_words.npy')[:,:4]))
    for p in ['../early/pred.npz','../decay/confirm.npz','../decay/bind_eval.npz']:
        assert not set(map(tuple,w[:,:4]))&set(map(tuple,np.load(p)['words'][:,:4]))
    old=np.arange(len(x))^2
    new=np.arange(len(x))^1
    m=Frozen(weights(200000))
    before=digest(m)
    np.savez('inputs.npz',words=w,events=x.numpy(),y3=labels(x,3),y8=labels(x,8))
    for arm in arms:
        result={}
        states=gather(m,x,arm)
        if arm[1]=='0':assert torch.equal(states[3][2],states[8][2])
        with np.load('fit'+arm+'.npz') as file:
            for d,state in states.items():
                s=restore(m,state)
                feat=features(s)
                for k,a in feat.items():
                    name=k+str(d)
                    z=score(a,file[name])
                    result[name]=z[:,0];result['wrong'+name]=z[:,1]
                    if arm[1]=='0' and k=='B':
                        assert np.array_equal(a,a[new])
                        np.testing.assert_allclose(z,z[new],atol=1e-5)
                for ctrl in arms:
                    with np.load('fit'+ctrl+'.npz') as c:
                        result['cross'+ctrl+'_'+str(d)]=score(feat['all'],c['all'+str(d)])[:,0]
                q=x[:,:2,:3]
                z=queries(m,s,q)
                result['native'+str(d)]=np.concatenate([z,queries(m,s,x[:,d:d+2,:3])],axis=1)
                if arm in ('10','11'):
                    for method,fields in [('bank',[2]),('fast',[0,1]),('whole',list(range(6)))]:
                        moved=tuple(a[old] if j in fields else a for j,a in enumerate(s))
                        pred=score(features(moved)['all'],file['all'+str(d)])[:,0]
                        result[method+str(d)]=pred
                        if method=='whole':np.testing.assert_allclose(pred,result['all'+str(d)][old],atol=1e-5)
                        if method=='bank':result['nativeB'+str(d)]=queries(m,moved,q)
                assert all(torch.equal(a,b) for a,b in zip(state,s))
                print(arm,d,flush=True);meter()
        assert all(np.isfinite(a).all() for a in result.values())
        np.savez_compressed('pred'+arm+'.npz',**result)
    assert digest(m)==before
    meter()
if __name__=='__main__':main()
