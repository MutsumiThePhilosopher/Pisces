from decompose import *
@torch.no_grad()
def main():
    d=np.load('support.npz')
    with np.load(out/'decompose.npz') as data:state={k:torch.tensor(data[k]) for k in ['base','before','after']}
    _,x=sample(json.loads(Path('support_reveal.json').read_text())['seed'],256)
    t=x[:128:2,:3].repeat_interleave(2,0)
    y=d['gold'][:128]
    q=torch.tensor(d['keys'][:128])
    for i,(a,b) in enumerate(d['layout'][:128]):
        t[i,a,:3]=t[i,b,:3]
        t[i,b,3:6,:6]=torch.tensor(y[i,0].reshape(3,6))
        t[i,a,3:6,:6]=torch.tensor(y[i,2].reshape(3,6))
    trailing=torch.cat([t[:,1:],x[:128,4:5]],1)
    with np.load('bind_train.npz') as p:
        clean=((extract('pre',trailing)-torch.tensor(p['center']))@torch.tensor(p['proj'])).reshape(-1,3,36)
    raw=dict(trailing=clean.numpy())
    near=(q[:,:2,None]-torch.eye(18)).abs()
    mask=np.load('shift.npz')['mask']
    tasks=torch.cat([q[:,:2],q[:,3:4],near.flatten(1,2)],1)
    rows=[];gains=[]
    for name,ref in [('before',state['base']),('after',clean)]:
        h=state[name]
        scores={}
        for mode,a in [('actual',h),('key',torch.cat([ref[:,:,:18],h[:,:,18:]],2)),('value',torch.cat([h[:,:,:18],ref[:,:,18:]],2)),('all',ref)]:
            scores[mode]=[]
            for seed in [11,23,47]:
                m=Presence('local')
                base=previous(seed)
                with np.load(f'local{seed}.npz') as b:m.load_state_dict({k:torch.tensor(b[k]) for k in m.state_dict()})
                z=base(a,tasks[:,:2])[0].numpy()
                s=m(base,a,tasks).numpy()
                tag=name+mode+str(seed)
                raw[tag]=z;raw[tag+'s']=s
                ok=((z>0)==y[:,:2]).all(-1)
                accepted=ok&(s[:,:2]>=0)
                if mode=='actual':
                    with np.load('shift.npz') as f:
                        assert np.array_equal(s[:,:2]>=0,f[name+str(seed)+'s'][:,:2]>=0)
                        assert np.array_equal(z>0,f[name+str(seed)][:,:2]>0)
                scores[mode].append(accepted[:,0].reshape(64,2).mean(1))
                rows.append(dict(history=name,swap=mode,seed=seed,raw=ok[:,0].mean(),latest=accepted[:,0].mean(),both=(accepted[::2,0]&accepted[1::2,0]).mean(),stable=accepted[:,1].mean(),easy=(s[:,2]<0).mean(),near=(s[:,3:].reshape(-1,2,18)[mask]<0).mean()))
        delta=np.array(scores['key'])-scores['value']
        draw=np.random.default_rng(710).integers(64,size=(10000,64))
        lo,hi=np.percentile(delta.mean(0)[draw].mean(1),[1.25,98.75])
        gains.append(dict(history=name,gain=delta.mean(),lo=lo,hi=hi,min_seed=delta.mean(1).min()))
    save(out/'cross.csv',rows);save(out/'gain.csv',gains)
    np.savez_compressed(out/'cross.npz',**raw);meter()
if __name__=='__main__':main()
