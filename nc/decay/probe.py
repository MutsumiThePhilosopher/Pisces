from lib import *
def extract(m,seed,n):
    w,x=sample(seed,n)
    store={};native={}
    for start in range(0,len(x),32):
        t=x[start:start+32]
        s=m.init(32)
        for i in range(6):
            s=run(m,s,t[:,i:i+1])
            if i not in (1,2,3,5):continue
            for key,parts in zip('FBA',[s[:2],s[2:3],s[3:]]):
                store.setdefault((i-1,key),[]).append(torch.cat([a.flatten(1) for a in parts],1).numpy())
            native.setdefault(i-1,[]).append(ask(m,s,t[:,:2,:3]))
    return w,x,{k:np.concatenate(v) for k,v in store.items()},{k:np.concatenate(v) for k,v in native.items()}
@torch.no_grad()
def main():
    m=Frozen(weights(200000))
    wt,xt,t,nt=extract(m,46400000,256)
    meter()
    w,x,v,n=extract(m,46500000,64)
    assert not set(map(tuple,w))&set(map(tuple,wt))
    y=2*xt[:,:2,3:6,:6].reshape(len(xt),36).numpy()-1
    out=dict(train=wt,test=w);rows=[]
    for d in n:
        grams=[];cross=[]
        def add(name,z):
            out[f'{name}{d}']=z
            a=(z>0)==x[:,:2,3:6,:6].reshape(len(x),2,18).numpy()
            rows.append(dict(d=d,model=name,**score(z,x),bit1=a[:,0].mean(),bit2=a[:,1].mean()))
            return a.reshape(64,-1).mean(1)
        add('native',n[d])
        for k in ['F','B','A','FBA']:
            if k!='FBA':
                a,b=t[d,k].astype('d'),v[d,k].astype('d')
                mu=a.mean(0)
                a-=mu;b-=mu
                r=(a*a).sum()/len(a)
                grams.append(a@a.T/r);cross.append(b@a.T/r)
                g,h=grams[-1],cross[-1]
            else:g,h=sum(grams),sum(cross)
            rhs=np.column_stack((y,np.roll(y,2,axis=0)))
            dual=np.linalg.solve(g+.1*np.eye(len(y)),rhs)
            out[f'dual_{k}{d}']=dual
            z,ctrl=np.split(h@dual,2,axis=1)
            delta=add(k,z.reshape(-1,2,18))-add(k+'roll',ctrl.reshape(-1,2,18))
            if d==1 and k=='FBA':
                draw=np.random.default_rng(710).integers(64,size=(10000,64))
                print('primary',delta.mean(),np.percentile(delta[draw].mean(1),[2.5,97.5]))
    save('probe.csv',rows)
    np.savez_compressed('probe.npz',**out);meter()
if __name__=='__main__':main()
