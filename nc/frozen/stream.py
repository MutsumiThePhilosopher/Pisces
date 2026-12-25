from evaluate import *
i,v,q=cases(8204,4,8,gap=9996)
g=gold(i,v,q)
np.savez_compressed('stream.npz',i=i,v=v,q=q,g=g)
with torch.no_grad():
    for k in arms:
        for seed in seeds:
            m=load(k,seed)
            s=None
            lo=0
            out={}
            for hi in (4,100,1000,10000):
                for j in range(lo,hi,100):
                    u=slice(j,min(j+100,hi))
                    s=m.encode(features(i[:,u],v[:,u]),s)
                y=m.answer(s,features(q))
                out['t'+str(hi)]=y.numpy()
                assert y.isfinite().all()
                lo=hi
                print(k,seed,hi,(y.argmax(-1).numpy()==g).mean(),cost(),flush=True)
            np.savez_compressed('stream/'+k+str(seed)+'.npz',**out)
