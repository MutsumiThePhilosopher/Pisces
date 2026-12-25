from pathlib import Path
import hashlib,os,numpy as np,resource,time,csv
root=Path(os.environ['REC'])/'files/pisces-h05-p1g/r1221a'
for name in ['depth.py','train.py','depth.npz','dev-thought-10045.npz','thought-10045.pt']:
    print(name,hashlib.sha256((root/name).read_bytes()).hexdigest())
a=np.load(root/'depth.npz')
d=np.load(root/'dev-thought-10045.npz')
t=a['target'];donor=a['donor']
np.testing.assert_array_equal(donor,np.roll(t.reshape(32,64,64),1,axis=1).reshape(t.shape))
for k,step in [('control25','75'),('freeze10','10'),('freeze25','25')]:np.testing.assert_array_equal(a[k]==t,d[step])
draw=np.random.default_rng(710).integers(32,size=(10000,32))
def ratio(x,mask):
    num=(x*mask).reshape(32,-1).sum(1)
    den=mask.reshape(32,-1).sum(1)
    return num.sum()/den.sum(),*np.percentile(num[draw].sum(1)/den[draw].sum(1),[2.5,97.5])
with open('depth.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['case','segment','own','exact','donor','measure','gain','lo','hi','eligible_bits'])
    for k in ['control25','freeze10','freeze25','swap10','swap25','swap50']:
        pred=a[k]
        for name,s in [('all',slice(None)),('first8',slice(8)),('last32',slice(32,64))]:
            own=(pred==t)[:,s]
            other=(pred==donor)[:,s]
            if k.startswith('swap'):
                mode='donor_gain_vs_final'
                mask=(t!=donor)[:,s]
                dif=other.astype(float)-(a['control25']==donor)[:,s]
            else:
                mode='final_gain_vs_frozen'
                mask=np.ones_like(own)
                dif=(a['control25']==t)[:,s].astype(float)-own
            w.writerow([k,name,own.mean(),own.all(1).mean(),other.mean(),mode,*ratio(dif,mask),mask.sum()])
print(time.process_time(),resource.getrusage(0).ru_maxrss)
