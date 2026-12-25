import os,sys
from pathlib import Path
out=Path.cwd()
os.chdir('../decay')
sys.path.insert(0,'.')
from support import *
@torch.no_grad()
def main():
    d=np.load('support.npz')
    saved=np.load('shift.npz')
    w,x=sample(json.loads(Path('support_reveal.json').read_text())['seed'],256)
    assert np.array_equal(w[:64],d['words'][:64])
    t=x[:128:2,:3].repeat_interleave(2,0)
    y=d['gold'][:128]
    q=torch.tensor(d['keys'][:128,:2])
    loc=d['layout'][:128]
    for i,(a,b) in enumerate(loc):
        t[i,a,:3]=t[i,b,:3]
        t[i,b,3:6,:6]=torch.tensor(y[i,0].reshape(3,6))
        t[i,a,3:6,:6]=torch.tensor(y[i,2].reshape(3,6))
    extra=x[:128,4:5]
    rows=[];raw={};diff={}
    with np.load('bind_train.npz') as b:mu,proj=map(torch.tensor,[b['center'],b['proj']])
    for name,events in [('base',t),('before',torch.cat([extra,t],1)),('after',torch.cat([t,extra],1))]:
        slots=((extract('pre',events)-mu)@proj).reshape(-1,3,36)
        raw[name]=slots.numpy()
        key,val=slots.split(18,dim=-1)
        ix=torch.arange(len(t))^1
        for seed in (11,23,47):
            m=Presence('local')
            base=previous(seed)
            with np.load(f'local{seed}.npz') as a:m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
            sim=base.q(2*q-1)@base.k(key).transpose(1,2)/32**.5
            att=(sim+base.pos).softmax(-1)
            z=(att@val).numpy()
            s=m(base,slots,q).numpy()
            tag=name+str(seed)
            assert np.array_equal(z>0,saved[tag][:,:2]>0)
            assert np.array_equal(s>=0,saved[tag+'s'][:,:2]>=0)
            raw[tag+'_attention']=att.numpy()
            cuts=dict(normal=z,unbiased=(sim.softmax(-1)@val).numpy(),swap_key=base(torch.cat([key[ix],val],-1),q)[0].numpy(),swap_val=(att@val[ix]).numpy())
            for k,a in cuts.items():raw[tag+k]=a
            for j in [0,1]:
                targets=y[:,j]
                physical=(loc[:,1] if j==0 else 3-loc.sum(-1))-int(name=='after')
                present=physical>=0
                kval=((key.numpy()>0)==q[:,j,None].numpy()).all(-1)
                vval=((val.numpy()>0)==targets[:,None]).all(-1)
                diff[name,j]=vval.any(1).astype(float)
                correct=((z[:,j]>0)==targets).all(-1)
                accepted=s[:,j]>=0
                for group,mask in [('all',np.ones(len(t),bool)),('retained',present),('outside',~present)]:
                    if not mask.any():continue
                    sub=mask&present
                    def at(a):return a[sub,physical[sub]].mean() if sub.any() else ''
                    def exact(k,ans=targets):return ((cuts[k][mask,j]>0)==ans[mask]).all(-1).mean()
                    rows.append(dict(history=name,seed=seed,role=['latest','stable'][j],group=group,n=mask.sum(),key_at=at(kval),val_at=at(vval),any_val=vval[mask].any(1).mean(),any_joint=(kval&vval)[mask].any(1).mean(),route=(att.numpy()[sub,j].argmax(-1)==physical[sub]).mean() if sub.any() else '',raw=correct[mask].mean(),joint=(correct&accepted)[mask].mean(),reject_good=(correct&~accepted)[mask].mean(),unbiased=exact('unbiased'),swap_key=exact('swap_key'),swap_val_donor=exact('swap_val',targets[np.arange(len(t))^1])))
        meter()
    draw=np.random.default_rng(710).integers(64,size=(10000,64))
    for j in [0,1]:
        delta=(diff['before',j]-diff['after',j]).reshape(64,2).mean(1)
        print(j,delta.mean(),np.percentile(delta[draw].mean(1),[2.5,97.5]))
    save(out/'decompose.csv',rows)
    np.savez_compressed(out/'decompose.npz',**raw)
    meter()
if __name__=='__main__':main()
