from support import *
@torch.no_grad()
def main():
    d=np.load('support.npz')
    w,x=sample(json.loads(Path('support_reveal.json').read_text())['seed'],256)
    t=x[:128:2,:3].repeat_interleave(2,0)
    y=d['gold'][:128]
    for i,(a,b) in enumerate(d['layout'][:128]):
        t[i,a,:3]=t[i,b,:3]
        t[i,b,3:6,:6]=torch.tensor(y[i,0].reshape(3,6))
        t[i,a,3:6,:6]=torch.tensor(y[i,2].reshape(3,6))
    assert all(np.array_equal(t[i,3-a-b,3:6,:6].numpy().flatten(),y[i,1]) for i,(a,b) in enumerate(d["layout"][:128]))
    extra=x[:128,4:5]
    keys=torch.tensor(d['keys'][:128])
    near=(keys[:,:3,None]-torch.eye(18)).abs()
    q=torch.cat([keys[:,:4],near.flatten(1,2)],1)
    mask=d['mask'][:128,:2]&(~(near[:,:2]==extra[:,:,:3,:6].reshape(128,1,1,18)).all(-1)).numpy()
    rows=[];raw=dict(mask=mask)
    with np.load('bind_train.npz') as b:mu,proj=map(torch.tensor,[b['center'],b['proj']])
    for name,events in [('base',t),('before',torch.cat([extra,t],1)),('after',torch.cat([t,extra],1))]:
        slots=((extract('pre',events)-mu)@proj).reshape(-1,3,36)
        for seed in [11,23,47]:
            m=Presence('local')
            base=previous(seed)
            with np.load(f'local{seed}.npz') as a:m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
            z=base(slots,q)[0][:,:3].numpy()
            s=m(base,slots,q).numpy()
            if name=='base':
                assert np.array_equal(s>=0,d['local'+str(seed)][:128]>=0)
                assert np.array_equal(z>0,d['vals'+str(seed)][:128]>0)
            raw[name+str(seed)]=z
            raw[name+str(seed)+'s']=s
            ok=((z>0)==y[:,:3]).all(-1)&(s[:,:3]>=0)
            old=((z[:,0]>0)==y[:,2]).all(-1)&(s[:,0]>=0)
            rows.append(dict(history=name,seed=seed,latest=ok[:,0].mean(),both=(ok[::2,0]&ok[1::2,0]).mean(),stable=ok[:,1].mean(),old=old.mean(),known=(s[:,:2]>=0).mean(),easy=(s[:,3]<0).mean(),near=(s[:,4:].reshape(-1,3,18)[:,:2][mask]<0).mean()))
        meter()
    np.savez_compressed('shift.npz',**raw);save('shift.csv',rows);meter()
if __name__=='__main__':main()
