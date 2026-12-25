from scores import *
g=read('stream.npz')['g']
rows=[]
for k in arms[:8]:
    for hi in [4,100,1000,10000]:
        z=np.stack([read('stream/'+k+str(seed)+'.npz')['t'+str(hi)] for seed in seeds]).astype(float)
        p=np.exp(z-z.max(-1,keepdims=True))
        p/=p.sum(-1,keepdims=True)
        ok=z.argmax(-1)==g
        rows.append(dict(k=k,n=hi,exact=ok.mean(),both=(ok[:,::2]&ok[:,1::2]).mean(),confidence=p.max(-1).mean(),brier=((p-np.eye(5)[g])**2).sum(-1).mean()))
save('stream.csv',rows)
