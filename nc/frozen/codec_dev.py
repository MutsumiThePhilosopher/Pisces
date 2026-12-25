from evaluate import *
from scores import save
def worlds():
    r=np.random.default_rng(90421)
    q=r.random((64,16)).argsort(1)[:,:4].repeat(2,0)
    a=r.integers(4,size=(64,3))
    v=np.stack([a,(a+r.integers(1,4,size=a.shape))%4],1).reshape(128,3)
    rev=(v[:,0]+r.integers(1,4,size=128))%4
    for j in range(1,128,2):
        while rev[j]==rev[j-1]:rev[j]=(v[j,0]+r.integers(1,4))%4
    for name in ['AB','ABC','overwrite','retract','initial_reset']:
        i=q[:,:3].copy()
        t=v.copy()
        if name=='AB':i,t=i[:,:2],t[:,:2]
        if name in ('overwrite','retract'):i[:,2]=q[:,0];t[:,2]=rev if name=='overwrite' else 4
        if name=='initial_reset':t[:,2]=4
        yield name,i,t,q

def native(m,c,i,v,q):
    x=torch.zeros(len(i),26,7)
    x[:,:6*i.shape[1],:6]=torch.tensor(c[np.stack([i,v+16],2)].reshape(len(i),-1,6))
    x[:,18]=x[:,22]=1
    out=[]
    for j in range(0,len(i),32):
        s=m.init(32)
        for row in x[j:j+32,:19].unbind(1):s=m.tick(s,row)
        h=tuple(t.repeat_interleave(4,0) for t in s)
        for row in torch.tensor(c[q[j:j+32]].reshape(128,3,6)).unbind(1):h=m.tick(h,F.pad(row,(0,1)))
        h=m.tick(h,torch.ones(128,7))
        z=[]
        for _ in range(3):
            h=m.tick(h,torch.zeros(128,7))
            z.append(m.linear('output_proj',h[-1]))
        out.append(torch.cat(z,1).reshape(32,4,18))
    return torch.cat(out).numpy()
@torch.no_grad()
def run():
    root=Path('codec_dev')
    root.mkdir(exist_ok=True)
    rows=[]
    for k in ['pre','init','wide','native200k','native0']:
        allscores={}
        for j,seed in enumerate(seeds):
            m=load({'native200k':'pre','native0':'init'}.get(k,k),seed)
            words=np.random.default_rng(91701+j).choice(2**18,21,replace=False)
            c=((words[:,None]>>np.arange(18))&1).astype('f')
            for name,i,v,q in worlds():
                g=gold(i,v,q)
                if k.startswith('native'):
                    z=native(m,c,i,v,q)
                    dist=((z[...,None,:]>0)!=c[16:]).sum(-1)
                    tied=(dist==dist.min(-1,keepdims=True)).sum(-1)>1
                    y=np.where(tied,-1,dist.argmin(-1))
                    exact=(dist.min(-1)==0)
                else:
                    z=predict(m,i,v,q)
                    y=z.argmax(-1)
                    exact=np.ones_like(y,bool)
                np.savez_compressed(root/f'{k}_{j}_{name}.npz',i=i,v=v,q=q,g=g,z=z,y=y,exact=exact,c=c)
                ok=(y==g)
                diff=g[::2]!=g[1::2]
                a=dict(known=ok[g!=4].mean(),exact_known=(ok&exact)[g!=4].mean(),changed_both=(ok[::2]&ok[1::2])[diff].mean(),invalid=(~exact).mean(),tie=(y<0).mean(),staleA=(y[:,0]==v[:,0]).mean())
                for p,f in enumerate('ABCD'):
                    a[f]=ok[:,p].mean()
                    a[f+'strict']=(ok&exact)[:,p].mean()
                rows.append(dict(arm=k,test=name,rep=j,**a))
                allscores.setdefault(name,[]).append(a)
            print(k,j,cost(),flush=True)
        for name,data in allscores.items():rows.append(dict(arm=k,test=name,rep='mean',**{key:np.mean([d[key] for d in data]) for key in data[0]}))
        save('codec.csv',rows)
run()
