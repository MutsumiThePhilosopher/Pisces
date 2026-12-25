from train import *
@torch.no_grad()
def fit():
    w,x=sample(47800000,1024)
    t=torch.tensor(np.load(here/'train_inputs.npz')['events'])
    extra=x[::2,5:6]
    assert not (t[:,:,:3]==extra[:,:,:3]).flatten(2).all(2).any()
    y=2*torch.cat([t[:,:,:6,:6].reshape(-1,3,36),t[:,:,6,6:7]],-1).flatten(1)-1
    f=extract('pre',torch.cat([extra,t],1))
    for arm in ['four','mixed']:
        if arm=='mixed':f[::2]=extract('pre',t[::2])
        mu,matrix=ridge(f,y)
        np.savez_compressed(here/(arm+'.npz'),center=mu.float().numpy(),proj=matrix.float().numpy())
        meter()
if __name__=='__main__':fit()
