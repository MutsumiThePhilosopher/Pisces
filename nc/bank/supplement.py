from score import *
def main():
    d=np.load('inputs.npz')
    rows=[]
    for arm in ('10','11'):
        f=np.load('pred'+arm+'.npz')
        for age in (3,8):
            y=d[f'y{age}'][:,:2]
            ix=np.arange(len(y))^2
            mask=y!=y[ix]
            for a,b in [('all','bank'),('all','fast'),('all','whole'),('native','nativeB')]:
                orig=f[a+str(age)][:,:2]
                z=f[b+str(age)][:,:2]
                change=(orig>0)!=(z>0)
                to=(z>0)==y[ix]
                own=(orig>0)==y
                eligible=mask&own
                assert eligible.any()
                rows.append(dict(arm=arm,d=age,read=a,intervention=b,logit_change=np.abs(orig-z).mean(),any_flip=change.any(-1).mean(),eligible_bits=eligible.sum(),transfer=to[eligible].mean(),donor_diff=to[mask].mean()-((orig>0)==y[ix])[mask].mean(),donor_exact=to.all(-1).mean()))
    write('transfers.csv',rows)
if __name__=='__main__':main()
