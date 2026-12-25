from itertools import product
from evaluate import *
from scores import save
@torch.no_grad()
def diagnostic():
    r=np.random.default_rng(733021)
    i=r.random((64,16)).argsort(1)[:,:3].repeat(2,0)
    v=r.integers(4,size=(64,3)).repeat(2,0)
    v[1::2,0]=(v[::2,0]+r.integers(1,4,size=64))%4
    m=load('pre',101)
    out={'i':i,'v':v}
    rows=[]
    for j in range(3):
        c=np.load(f'codec_dev/native200k_{j}_ABC.npz')['c']
        x=torch.zeros(128,19,7)
        x[:,:18,:6]=torch.tensor(c[np.stack([i,v+16],2)].reshape(128,18,6))
        x[:,18]=1
        predicted={}
        for offset in range(0,128,32):
            sl=slice(offset,offset+32)
            ix=torch.arange(32)^1
            def hist(lock):
                s=m.init(32)
                for row in x[sl].unbind(1):s=m.tick(s,row,lock)
                return s
            keys=torch.tensor(c[i[sl,:2]].reshape(64,3,6))
            def read(name,s,lock=False):
                h=tuple(t.repeat_interleave(2,0) for t in s)
                for row in keys.unbind(1):h=m.tick(h,F.pad(row,(0,1)),lock)
                h=m.tick(h,torch.ones(64,7),lock)
                z=[]
                for _ in range(3):
                    h=m.tick(h,torch.zeros(64,7),lock)
                    z.append(m.linear('output_proj',h[-1]))
                predicted.setdefault(name,[]).append(torch.cat(z,1).reshape(32,2,18).numpy())
            s=hist(False)
            read('full',s)
            for flags in product((0,1),repeat=4):
                k="".join(map(str,flags))
                ids=[p for p in range(6) if flags[min(p,3)]]
                read(k,tuple(t[ix] if l in ids else t for l,t in enumerate(s)))
        for k,p in predicted.items():
            z=np.concatenate(p)
            out[k+str(j)]=z
            gold=c[v[:,:2]+16]
            ok=((z>0)==gold).all(-1)
            donor=((z[:,0]>0)==gold[np.arange(128)^1,0]).all(-1)
            rows.append(dict(rep=j,action=k,A=ok[:,0].mean(),B=ok[:,1].mean(),A_both=(ok[::2,0]&ok[1::2,0]).mean(),A_donor=donor.mean()))
        print(j,cost(),flush=True)
    for key in predicted:
        sel=[w for w in rows if w['action']==key]
        rows.append(dict(rep='mean',action=key,**{name:np.mean([w[name] for w in sel]) for name in ['A','B','A_both','A_donor']}))
    save('joint.csv',rows)
    np.savez_compressed('joint.npz',**out)
diagnostic()
with np.load('paths.npz') as p,np.load('joint.npz') as q:
    for j in range(3):
        for name,key in dict(full='0000',all='1111',stm='0100',ltm='0010',rest='1001').items():
            np.testing.assert_array_equal(p[name+str(j)],q[key+str(j)])
print('repeated logits match',cost())
