from common import *
@torch.no_grad()
def run(step):
    m=Frozen(weights(step))
    r=np.random.default_rng(65021)
    data={}
    for k in [1,2,3,0]:
        n=k or 2
        ids=np.stack([r.choice(2**18,3*n,replace=False) for _ in range(128)])
        bits=((ids[...,None]>>np.arange(18))&1).astype('f').reshape(128,3*n,3,6)
        keys=bits[:,:n].repeat(2,0)
        if not k:keys[:,1]=keys[:,0]
        values=bits[:,n:].reshape(256,n,3,6)
        x=np.zeros((256,26,7),'f')
        x[:,:6*n,:6]=np.stack([keys,values],2).reshape(256,6*n,6)
        x[:,18]=x[:,22]=1
        logits=[]
        for batch in torch.tensor(x).split(32):
            j=len(logits)*32
            s=m.init(len(batch))
            for row in batch[:,:19].unbind(1):s=m.tick(s,row)
            out=[]
            for p in range(k or 1):
                t=s
                for row in torch.tensor(keys[j:j+32,p]).unbind(1):t=m.tick(t,F.pad(row,(0,1)))
                t=m.tick(t,batch[:,22])
                pred=[]
                for row in batch[:,23:].unbind(1):
                    t=m.tick(t,row)
                    pred.append(m.linear('output_proj',t[-1]))
                out.append(torch.stack(pred,1))
            logits.append(torch.stack(out,1))
        z=torch.cat(logits).numpy()
        for name,a in [('keys',keys),('values',values),('z',z)]:data[name+str(k)]=a
        same=(z>0)==values
        ok=same.all((2,3))
        print(step,k,'bit',same.mean(),'byindex',ok.mean(0),'both', (ok[::2]&ok[1::2]).mean(),cost(),flush=True)
    np.savez_compressed('native'+str(step)+'.npz',**data)
for step in (200000,0):run(step)
