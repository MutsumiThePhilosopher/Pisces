from train import *
@torch.no_grad()
def main():
    m=Frozen(weights(200000))
    def features(t):
        fields=[torch.cat(a).flatten(1) for a in zip(*[encode(m,u) for u in t.split(32)])]
        return dict(F=torch.cat(fields[:2],1),B=fields[2],all=torch.cat(fields,1))
    _,x=sample(48200000,1024)
    t=x[::2,:4]
    target=t[:,[0,3],3:6,:6].reshape(-1,36)*2-1
    fits={k:ridge(a,target) for k,a in features(t).items()}
    meter()
    seed=json.loads((here/'R4reveal.json').read_text())['seed']
    w,rev,h=make(seed,64)
    def second(k):
        return torch.where(torch.tensor(rev==0)[:,None,None,None],h[k+'1'][1],h[k+'0'][1])
    a=torch.cat([h['pre'][1],second('r'),second('w')],1)
    b=a.clone()
    b[:,0,3:6,:6]=torch.tensor((w[:,11,None]>>np.arange(18))&1).reshape(-1,3,6)
    t=torch.cat([a,b],0)
    y=t[:,[0,3],3:6,:6].reshape(2,64,2,18).bool()
    assert (y[0,:,0]!=y[1,:,0]).any(-1).all()
    out=dict(y=y.numpy(),events=t.numpy());rows=[]
    for name,f in features(t).items():
        mu,mat=fits[name]
        z=((f.double()-mu)@mat).reshape_as(y)
        out[name]=z.numpy()
        dist=(f[:64]-f[64:]).norm(dim=1)
        out[name+'_distance']=dist.numpy()
        mask=y[0,:,0]!=y[1,:,0]
        correct=(z>0)==y
        effect=(z[0,:,0]-z[1,:,0])*(y[0,:,0].double()-y[1,:,0].double())
        rows.append(dict(fields=name,both=correct[:,:,0].all(2).all(0).double().mean().item(),single=correct[:,:,0].all(2).double().mean().item(),changed=correct[:,:,0].all(0)[mask].double().mean().item(),delta=(effect[mask]>0).double().mean().item(),assignment=(effect.sum(1)>0).double().mean().item(),latest=correct[:,:,1].all(2).all(0).double().mean().item(),distance=dist.mean().item()))
        np.savez_compressed(here/f'outside_{name}.npz',mu=mu.float().numpy(),matrix=mat.float().numpy())
    save(here/'outside.csv',rows)
    np.savez_compressed(here/'outside.npz',**out);meter()
if __name__=='__main__':main()
