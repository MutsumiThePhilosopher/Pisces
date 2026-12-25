from score import save
import numpy as np
def correct(root,files,out):
    rows=[]
    for s in ['a','b']:
        w=np.load(f'{root}/{s}.npz')
        gold=w['labels'][:,:,-1];target=w['labels'][:,:,2]
        nonlast=target!=w['last'][:,0,None]
        diff=gold[::2]!=gold[1::2]
        for k in files:
            z=np.stack([np.load(f'{root}/{s}_{k}_{seed}.npz')['4'].argmax(-1) for seed in [11,23,47]])
            ok=z==gold
            valid=nonlast[::2]&nonlast[1::2]&diff
            rows.append(dict(split=s,k=k,nonlast_n=nonlast.sum(),nonlast=ok[:,nonlast].mean(),changed_nonlast_n=valid.sum(),changed_nonlast=(ok[:,::2]&ok[:,1::2])[:,valid].mean(),preserved=(ok[:,::2]&ok[:,1::2])[:,~diff].mean(),orig_correct_to_wrong=(~ok[:,1::2])[ok[:,::2]&~diff].mean()))
    save(out,rows)
if __name__=='__main__':correct('out',['plain','h','mem','hff','plainff','memff','stop'],'nonlast.csv')
