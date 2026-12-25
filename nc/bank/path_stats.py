from score import *
def stats():
    rows=[];contrast=[]
    f=np.load('path.npz')
    g=np.load('inputs.npz')
    ix=np.arange(256)^2
    draws=np.random.default_rng(710).integers(64,size=(10000,64))
    for d in (3,8):
        y=g['y'+str(d)]
        old=y[:,:2]
        differ=old!=old[ix]
        denom=differ.reshape(64,-1).sum(1)
        for arm in ('11','10'):
            p=np.load('pred'+arm+'.npz')
            for name in ['all','native','B','F']:
                actual=p[name+str(d)]
                early=f[arm+name+str(d)]
                tests=dict(clean=actual,early=early,full=actual[ix])
                if name in ('all','native'):
                    late=p[('bank' if name=='all' else 'nativeB')+str(d)]
                    tests['late']=late
                    delta=(((early[:,:2]>0)==old[ix]).astype(float)-((late[:,:2]>0)==old[ix]))*differ
                    num=delta.reshape(64,-1).sum(1)
                    lo,hi=np.percentile(num[draws].sum(1)/denom[draws].sum(1),[2.5,97.5])
                    contrast.append(dict(d=d,arm=arm,model=name,gain=num.sum()/denom.sum(),lo=lo,hi=hi))
                for method,z in tests.items():
                    pred=z[:,:2]>0
                    own=pred==old;donor=pred==old[ix]
                    rows.append(dict(d=d,arm=arm,model=name,swap=method,own=own.all(-1).mean(),donor=donor.all(-1).mean(),own_info=own[differ].mean(),donor_info=donor[differ].mean(),new=((z[:,2:]>0)==y[:,2:]).all(-1).mean() if z.shape[1]==4 else ''))
    write('path.csv',rows);write('path_effects.csv',contrast)
if __name__=='__main__':stats()
