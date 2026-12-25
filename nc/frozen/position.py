from evaluate import *
@torch.no_grad()
def run():
    m=load('pre',101)
    r=np.random.default_rng(816121)
    symbols=np.stack([r.choice(2**18,6,replace=False) for _ in range(128)])
    bits=((symbols[...,None]>>np.arange(18))&1).astype('f').reshape(128,6,3,6)
    output={'symbols':symbols}
    latest={}
    for kind in ['unique2','unique3','conflict2','conflict3']:
        x=np.zeros((256,26,7),'f')
        b=bits.repeat(2,0)
        b[1::2,1::4]=b[1::2,1::4][:,::-1]
        if kind.startswith('conflict'):b[:,0]=b[:,4]
        if kind.endswith('2'):b[:,2:]=b[:,[4,5,2,3]]
        x[:,:18,:6]=b.reshape(256,18,6)
        x[:,18]=x[:,22]=1
        p=int(kind[-1])*2-2; x[:,19:22,:6]=b[:,p]
        out=[]
        for batch in torch.tensor(x).split(32):
            s=m.init(len(batch))
            zs=[]
            for j,row in enumerate(batch.unbind(1)):
                s=m.tick(s,row)
                if j>=23:zs.append(m.linear('output_proj',s[-1]))
            out.append(torch.stack(zs,1))
        z=torch.cat(out).numpy()
        output[kind]=z
        old=((z>0)==b[:,1]).all((1,2))
        new=((z>0)==b[:,p+1]).all((1,2))
        latest[kind]=new.reshape(-1,2).mean(1)
        print(kind,'latest',new.mean(),'earlier',old.mean(),'neither',(~(old|new)).mean(),'both',new.reshape(-1,2).all(1).mean(),cost(),flush=True)
    diff=(latest['conflict3']-latest['unique3'])-(latest['conflict2']-latest['unique2'])
    print(diff.mean(),np.quantile(diff[np.random.default_rng(710).integers(128,size=(10000,128))].mean(1),[.025,.975]))
    np.savez_compressed('position.npz',**output)
run()
