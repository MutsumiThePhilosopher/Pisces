from base import *
def train_data():
    w,x=sample(47400000,256)
    return w,x[::2,:10].clone()
def labels(x,d):
    return torch.cat([x[:,:2],x[:,d:d+2]],1)[:,:,3:6,:6].reshape(len(x),4,18).numpy()
def features(s):
    a=[z.flatten(1).numpy() for z in s]
    return {'F':np.column_stack(a[:2]),'B':a[2],'all':np.column_stack(a)}
def solve(x,y):
    a=x.astype('d')
    mu=a.mean(0)
    a-=mu
    scale=(a*a).sum()/len(a)
    if scale<1e-12:
        return np.zeros((a.shape[1]+1,y.shape[1]),'f')
    proj=a.T@np.linalg.solve(a@a.T+.1*scale*np.eye(len(a)),y)
    return np.vstack([proj,-mu@proj]).astype('f')
def score(x,params):
    return (x@params[:-1]+params[-1]).reshape(len(x),-1,4,18)
def gather(m,x,arm):
    tmp={}
    pre,suf=arm
    for u in x.split(32):
        s=m.init(len(u))
        s=advance(m,s,u[:,:2],pre=='0')
        if pre=='0':assert torch.equal(s[2],m.init(len(u))[2])
        start=s[2].clone()
        for l,r in ((2,5),(5,10)):
            s=advance(m,s,u[:,l:r],suf=='0')
            if suf=='0':assert torch.equal(s[2],start)
            tmp.setdefault(r-2,[]).append(s)
    return {d:tuple(torch.cat(ts) for ts in zip(*rows)) for d,rows in tmp.items()}
arms=('11','10','01','00')
@torch.no_grad()
def fit():
    w,x=train_data()
    m=Frozen(weights(200000))
    before=digest(m)
    np.save('train_words.npy',w)
    for arm in arms:
        output={}
        for d,s in gather(m,x,arm).items():
            y=2*labels(x,d).reshape(len(x),-1)-1
            target=np.column_stack((y,np.roll(y,1,axis=0)))
            for k,a in features(s).items():
                params=solve(a,target)
                output[k+str(d)]=params
                print(arm,d,k,((score(a,params)[:,0]>0)==labels(x,d)).mean(),flush=True)
        np.savez_compressed('fit'+arm+'.npz',**output)
        meter()
    assert digest(m)==before
if __name__=='__main__':fit()
