from evaluate import *
@torch.no_grad()
def run():
    m=load('pre',101)
    r=np.random.default_rng(961227)
    symbols=np.stack([r.choice(2**18,6,replace=False) for _ in range(256)])
    bits=((symbols[...,None]>>np.arange(18))&1).astype('f').reshape(256,6,3,6)
    output={'symbols':symbols}
    latest={}
    for kind in ['unique','conflict','repeat']:
        x=np.zeros((512,26,7),'f')
        b=bits.repeat(2,0)
        b[1::2,1::4]=b[1::2,1::4][:,::-1]
        if kind!='unique':b[:,0]=b[:,4]
        if kind=='repeat':b[:,1]=b[:,5]
        x[:,:18,:6]=b.reshape(512,18,6)
        x[:,18]=x[:,22]=1
        x[:,19:22,:6]=b[:,4]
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
        new=((z>0)==b[:,5]).all((1,2))
        latest[kind]=new.reshape(-1,2).mean(1)
        print(kind,'latest',new.mean(),'earlier',old.mean(),'neither',(~(old|new)).mean(),'both',new.reshape(-1,2).all(1).mean(),cost(),flush=True)
    diff=latest['conflict']-latest['unique']
    print(diff.mean(),np.quantile(diff[np.random.default_rng(710).integers(256,size=(10000,256))].mean(1),[.025,.975]))
    np.savez_compressed('conflict.npz',**output)
    i,v,q=cases(8204,4,8,gap=96)
    g=gold(i,v,q)
    data=dict(i=i,v=v,q=q,g=g)
    for k in arms:
        z=np.stack([predict(load(k,seed),i,v,q) for seed in seeds])
        data[k]=z
        print(k,(z.argmax(-1)==g).mean(),cost(),flush=True)
    np.savez_compressed('hundred.npz',**data)
run()
