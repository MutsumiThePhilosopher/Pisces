from metrics import *
d=np.load('test_decisions.npz')
seedlist=[11,23,47]
def read(h,metric):
    return np.stack([d[f'{h}{s}_{metric}'] for s in seedlist])
draw=np.random.default_rng(710).integers(128,size=(10000,128))
r=[];summ=[]
for tag in ['real_visible','real_old','blind_visible','blind_masked','real_masked']:
    v={k:read(tag,k) for k in ['pre','stale','joint','local','reset','zero','stable','rewrite','easy','near','f_pair','g_pair']}
    common=read('real_visible','pre')&read('real_old','pre')&read('blind_masked','pre')
    summ.append(dict(arm=tag,**{k:x.mean() for k,x in v.items()},common=common.sum(),stale_common=v['stale'][common].mean() if common.any() else ''))
for contrast in ['blind_visible','blind_masked','real_old']:
    for metric in ['joint','local','reset','zero','stable','rewrite','f_pair','g_pair']:
        delta=read('real_visible',metric).astype(float)-read(contrast,metric)
        lo,hi=np.percentile(delta.mean((0,2))[draw].mean(1),[1.25,98.75])
        r.append(dict(control=contrast,metric=metric,gain=delta.mean(),lo=lo,hi=hi,minseed=delta.mean((1,2)).min()))
save('effects.csv',r);save('summary.csv',summ)
