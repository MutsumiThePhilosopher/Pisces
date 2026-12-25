from support import *
@torch.no_grad()
def main():
    assert sha('support_reveal.json')==Path('SUPPORT_COMMITMENT').read_text().strip()
    slots,q,v,near,mask,y,l,w=setup(json.loads(Path('support_reveal.json').read_text())['seed'],True)
    for path in ['update_train','update','bind_train','bind_eval','match','confirm','revision']:
        assert not set(map(tuple,w[:128,:6]))&set(map(tuple,np.load(path+'.npz')['words'][:,:6]))
    raw=dict(words=w[:128],keys=q.numpy(),valid=v.numpy(),mask=mask.numpy(),gold=y.numpy(),layout=l)
    queries=torch.cat([q[:,:4],near.flatten(1,2)],1)
    for seed in (11,23,47):
        base=previous(seed)
        z,s=base(slots,queries)
        raw['vals'+str(seed)]=z[:,:3].numpy()
        raw['d8'+str(seed)]=s.numpy()
        for mode in ['sorted','local']:
            m=Presence(mode)
            with np.load(f'{mode}{seed}.npz') as a:m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
            score=m(base,slots,queries)
            assert torch.isfinite(score).all()
            torch.testing.assert_close(score.flip(1),m(base,slots,queries.flip(1)),atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(score[:,:1],m(base,slots,queries[:,:1]),atol=1e-5,rtol=1e-5)
            raw[mode+str(seed)]=score.numpy()
    np.savez_compressed('support.npz',**raw);meter()
if __name__=='__main__':main()
