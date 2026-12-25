from stats import *
d=np.load('update.npz')
y=d['gold']
rows=[]
for seed in [11,23,47]:
    for tag in ['orig','flat','pos']:
        k=tag+str(seed)
        guess=d[k]>0
        accept=d[k+'s']>=0 if tag!='orig' else np.ones(guess.shape[:2],bool)
        for name,ix,n in [('conflict',slice(0,256),2),('unique',slice(256,512),3)]:
            hit=(guess[ix]==y[ix]).all(-1)
            use=accept[ix]
            rows.append(dict(model=k,case=name,raw=hit[:,0].mean(),latest=(hit[:,0]&use[:,0]).mean(),stable=(hit[:,1]&use[:,1]).mean(),reject=1-use[:,0].mean(),known=(hit[:,:n]&use[:,:n]).mean(),obsolete=(use[:,0]&(guess[ix,0]==y[ix,2]).all(-1)).mean()))
save('extra.csv',rows)
