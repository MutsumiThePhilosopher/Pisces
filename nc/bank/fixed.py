import sys,os
from pathlib import Path
here=Path.cwd()
sys.path.insert(0,str(Path('../keyfit').resolve()))
from evaluate_key import *
from stats import save as dump
@torch.no_grad()
def main():
    w,x,l=prepare(47500000,48,True)
    for p in [here/'train_words.npy',here/'inputs.npz',Path('../keyfit/fit.npz'),Path('../keyfit/p0.npz'),Path('support.npz')]:
        d=np.load(p)
        u=d if p.suffix=='.npy' else d['words']
        assert not set(map(tuple,w[:,:6]))&set(map(tuple,u[:,:6]))
    with np.load('bind_train.npz') as a:mu,proj=[torch.tensor(a[k]) for k in ['center','proj']]
    with np.load('../keyfit/fit.npz') as a:km,kp=[torch.tensor(a[k]) for k in ['mixed_mu','mixed_proj']]
    raw=dict(words=w,layout=l);scores=[];effects=[]
    for p in (0,3,8):
        events=torch.cat([x[:,3:3+p],x[:,:3]],1)
        read={}
        for arm in ('pre','lock'):
            f=extract(arm,events)
            q,y,mask=test_questions(x,l,p)
            raw[f'y{p}']=y.numpy()
            raw[f'q{p}']=q.numpy()
            raw[f'mask{p}']=mask.numpy()
            a=((f-mu)@proj).reshape(len(f),3,36)
            b=((f-km)@kp).reshape(len(f),3,36)
            for rep,v in [('orig',a),('keys',torch.cat([b[:,:,:18],a[:,:,18:]],2))]:
                pairs=[]
                for seed in (11,23,47):
                    model=previous(seed)
                    gate=Presence('local')
                    with np.load(f'local{seed}.npz') as h:gate.load_state_dict({k:torch.tensor(h[k]) for k in gate.state_dict()})
                    z=model(v,q)[0][:,:3]
                    s=gate(model,v,q)
                    torch.testing.assert_close(z[:,:1],model(v,q[:,:1])[0],atol=1e-5,rtol=1e-5)
                    tag=f'{p}_{arm}_{rep}_{seed}'
                    raw[tag]=z.numpy();raw[tag+'_s']=s.numpy()
                    ok=((z>0)==y[:,:3]).all(-1)&(s[:,:3]>=0)
                    both=ok[::2,0]&ok[1::2,0]
                    pairs.append(both.numpy())
                    scores.append(dict(prefix=p,arm=arm,projection=rep,seed=seed,latest=ok[:,0].double().mean().item(),both=both.double().mean().item(),stable=ok[:,1].double().mean().item(),early=ok[:,2].double().mean().item() if p else '',easy=(s[:,3]<0).double().mean().item(),near=(s[:,4:][mask]<0).double().mean().item(),known=(s[:,:2]>=0).double().mean().item()))
                read[arm,rep]=np.array(pairs,float)
            meter()
        for rep in ('orig','keys'):
            delta=read['lock',rep]-read['pre',rep]
            draw=np.random.default_rng(710).integers(48,size=(10000,48))
            lo,hi=np.percentile(delta.mean(0)[draw].mean(1),[1.25,98.75])
            effects.append(dict(prefix=p,projection=rep,pre=read['pre',rep].mean(),lock=read['lock',rep].mean(),gain=delta.mean(),lo=lo,hi=hi,minseed=delta.mean(1).min()))
    np.savez_compressed(here/'fixed.npz',**raw)
    dump(here/'fixed.csv',scores);dump(here/'fixed_effects.csv',effects)
    meter()
if __name__=='__main__':main()
