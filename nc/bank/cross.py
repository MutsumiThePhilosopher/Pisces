from score import *
d=np.load('inputs.npz')
draws=np.random.default_rng(710).integers(64,size=(10000,64))
rows=[]
for age in [3,8]:
    def value(e,r,role):
        with np.load('pred'+e+'.npz') as f:
            ok=(f['cross'+r+'_'+str(age)]>0)==d['y'+str(age)]
        if role=='early_bit':return ok[:,:2].reshape(64,-1).mean(1)
        return ok[:,2:].reshape(64,2,2,2,18).all(-1).all(2).mean((1,2))
    for role in ['early_bit','new_both']:
        a,b,c,g=[value(e,r,role) for e,r in [('11','11'),('10','11'),('11','10'),('10','10')]]
        state=((b-a)+(g-c))/2
        read=((c-a)+(g-b))/2
        np.testing.assert_allclose(state+read,g-a,atol=1e-12)
        for name,x in [('orig',a),('hold_only',b),('refit_only',c),('hold_refit',g),('state',state),('read',read),('interaction',g-b-c+a)]:
            lo,hi=np.percentile(x[draws].mean(1),[2.5,97.5])
            rows.append(dict(age=age,metric=role,term=name,estimate=x.mean(),lo=lo,hi=hi))
write('cross.csv',rows)
