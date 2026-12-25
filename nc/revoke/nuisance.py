from train import *
def make4(x,kind):
    t=x[:,:4].clone()
    if kind!='distinct':
        t[:,2:4,:3]=t[:,1:2,:3]
        t[:,2,3:6]=0
        t[:,2,6,6]=int(kind=='reset')
    return t
@torch.no_grad()
def main():
    _,x=sample(48200000,1024)
    t=make4(x[::2],'reset')
    target=t[:,0,3:6,:6].reshape(-1,18)*2-1
    mu,mat=ridge(extract('pre',t),target)
    np.savez_compressed(here/'matched.npz',mu=mu.float().numpy(),matrix=mat.float().numpy())
    p=np.load(here/'outside_F.npz')
    fits={'different':(torch.tensor(p['mu']),torch.tensor(p['matrix'][:,:18])),'matched':(mu.float(),mat.float())}
    meter()
    w,x=sample(48210000,128)
    x=x[::2]
    out=dict(words=w);rows=[]
    for k in ['reset','zero','distinct']:
        batches=[]
        for v in [0,1]:
            for s in [0,1]:
                u=x[:,:4].clone()
                if v:u[:,0,3:6]=x[:,5,3:6]
                if s:u[:,1:4]=x[:,6:9]
                batches.append(make4(u,k))
        t=torch.cat(batches)
        f=extract('pre',t)
        y=t[:,0,3:6,:6].reshape(2,2,128,18).bool()
        assert torch.equal(y[:,0],y[:,1])
        delta=y[1,0].float()-y[0,0].float()
        both={}
        for name,(mu,mat) in fits.items():
            z=((f-mu)@mat).reshape_as(y)
            out[k+'_'+name]=z.numpy()
            correct=((z>0)==y).all(-1)
            v=z[1]-z[0];s=z[:,1]-z[:,0]
            def rms(a):return a.square().mean().sqrt().item()
            hit=correct.all(0)
            both[name]=hit[0].numpy()
            rows.append(dict(stage=k,projection=name,single=correct.double().mean().item(),paired=hit[0].double().mean().item(),alternate=hit[1].double().mean().item(),direction=((v*delta)[:,delta!=0]>0).double().mean().item(),signal=rms(v),suffix=rms(s),ratio=rms(s)/rms(v),interaction=rms(v[1]-v[0])/rms(v),avg=((z.mean(1)>0)==y[:,0]).all(2).all(0).double().mean().item()))
        diff=both['matched'].astype(float)-both['different']
        draw=np.random.default_rng(48220000).integers(128,size=(10000,128))
        print(k,diff.mean(),np.quantile(diff[draw].mean(1),[.025,.975]));meter()
    save(here/'nuisance.csv',rows);np.savez_compressed(here/'nuisance.npz',**out);meter()
if __name__=='__main__':main()
