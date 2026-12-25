import numpy as np,csv
def save(name,rows):
    with open(name,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    f=np.load('confirm.npz')
    w=f['words']
    assert all(len(set(row))==68 for row in w)
    y=np.repeat(w[:,[1,3]],2,0)
    y[1::2]=y[1::2,::-1]
    old=np.repeat(w[:,[65,67]],2,0)
    rows=[];both={}
    for k in f:
        if k=='words':continue
        stage,arm=k.split('_')
        p=(f[k]>0)@(2**np.arange(18))
        ok=p==(y if stage=='new' else old)
        b=(ok[::2]&ok[1::2]).mean(1)
        if stage=='new':both[arm]=b
        rows.append(dict(stage=stage,arm=arm,exact=ok.mean(),hit=ok.sum(),first=ok[:,0].mean(),second=ok[:,1].mean(),both=b.mean() if stage=='new' else ''))
    save('confirm.csv',rows)
    draws=np.random.default_rng(710).integers(64,size=(10000,64))
    contrasts=[]
    for k in ['keep','B','postwrite','other']:
        d=both['PS']-both[k]
        lo,hi=np.percentile(d[draws].mean(1),[.625,99.375])
        contrasts.append(dict(control=k,gain=d.mean(),lo=lo,hi=hi))
    save('contrasts.csv',contrasts)
if __name__=='__main__':main()
