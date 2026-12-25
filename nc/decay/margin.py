from update import *
@torch.no_grad()
def main():
    d=np.load('update.npz')
    q=torch.tensor(d['questions'])
    slots=torch.tensor(d['slots'])
    y=torch.tensor(d['gold'])
    out={};rows=[]
    for seed in [11,23,47]:
        m=Update(True)
        with np.load(f'pos{seed}.npz') as f:m.load_state_dict({k:torch.tensor(f[k]) for k in m.state_dict()})
        for name,start,n in [('conflict',0,2),('unique',256,3)]:
            sl=slice(start,start+256)
            keys=q[sl,:n]
            neighbours=(keys[:,:,None,:]-torch.eye(18)).abs().flatten(1,2)
            valid=~(neighbours[:,:,None]==keys[:,None]).all(-1).any(-1)
            z,s=m(slots[sl],keys)
            _,absent=m(slots[sl],neighbours)
            a=s.numpy().flatten()
            b=absent[valid].numpy()
            cut=np.unique(np.r_[a,b])
            x=1-np.searchsorted(np.sort(a),cut)/len(a)
            r=np.searchsorted(np.sort(b),cut)/len(b)
            upper=np.minimum(x,r).max()
            out[name+str(seed)]=absent.numpy()
            for i in range(n):
                ii=slice(i*18,(i+1)*18)
                v=valid[:,ii]
                pos=d['layout'][sl]
                k=[pos[:,1],2*0+3-pos.sum(1),pos[:,0]][i]
                recon=slots[sl][np.arange(len(k)),k]
                rows.append(dict(seed=seed,case=name,key=i,excluded=(~v).sum().item(),accept=(s[:,i]>=0).float().mean().item(),reject=(absent[:,ii][v]<0).float().mean().item(),unmasked=((z[:,i]>0)==y[sl,i]).all(-1).float().mean().item(),key_recon=((recon[:,:18]>0)==keys[:,i]).all(-1).float().mean().item(),val_recon=((recon[:,18:]>0)==y[sl,i]).all(-1).float().mean().item(),old_recon=((slots[sl][np.arange(len(k)),pos[:,0],18:]>0)==y[sl,2]).all(-1).float().mean().item(),upper=upper))
    save('margin.csv',rows);np.savez_compressed('margin.npz',**out);meter()
if __name__=='__main__':main()
