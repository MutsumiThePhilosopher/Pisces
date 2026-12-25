from update import *
@torch.no_grad()
def main():
    assert sha('update_reveal.json')==Path('UPDATE_COMMITMENT').read_text().strip()
    seed=json.loads(Path('update_reveal.json').read_text())['seed']
    slots,q,y,p,valid,o,l,w=data(seed,True)
    for path in ['update_train','bind_train','bind_eval','match','confirm']:
        assert not set(map(tuple,w[:128,:6]))&set(map(tuple,np.load(path+'.npz')['words'][:,:6]))
    inv=o.argsort(1)
    ix=torch.arange(len(y))[:,None]
    raw=dict(slots=slots.numpy(),questions=q[ix,inv].numpy(),gold=y[ix,inv].numpy(),orders=o,layout=l,words=w[:128])
    assert np.array_equal(raw['gold'][:256],raw['gold'][256:])
    assert np.array_equal(raw['questions'][:256,:2],raw['questions'][256:,:2])
    for seed in [11,23,47]:
        base=Reader()
        with np.load(f'head{seed}.npz') as a:base.load_state_dict({k:torch.tensor(a[k]) for k in base.state_dict()})
        raw['orig'+str(seed)]=base(slots.flatten(1),q,0,torch.eye(108))[ix,inv].numpy()
        for mode in ['pos','flat']:
            name=mode+str(seed)
            m=Update(mode=='pos')
            with np.load(name+'.npz') as d:m.load_state_dict({k:torch.tensor(d[k]) for k in m.state_dict()})
            z,h=m(slots,q)
            for i in range(5):
                a,b=m(slots,q[:,i:i+1])
                torch.testing.assert_close(a,z[:,i:i+1],atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(b,h[:,i:i+1],atol=1e-5,rtol=1e-5)
            raw[name]=z[ix,inv].numpy()
            raw[name+'s']=h[ix,inv].numpy()
    np.savez_compressed('update.npz',**raw);meter()
if __name__=='__main__':main()
