from score import save
import numpy as np
x=np.load('oss_inputs.npz')
blocks=len(x['blocks'])
draws=np.random.default_rng(710).integers(blocks,size=(10000,blocks))
rows=[];effects=[]
def contrast(c,k,ref,d):
    lo,hi=np.percentile(d.mean(0)[draws].mean(1),[2.5,97.5])
    effects.append(dict(context=c,model=k,other=ref,diff=d.mean(),lo=lo,hi=hi,positive=(d.mean(1)>0).sum()))
scores={}
for cond in ['within','mixed']:
    a=np.load('oss/'+cond+'.npz')
    y=a['y'];known=y!=4
    overlap=x['overlap'][a['qi']]>0
    nm={}
    for k in a:
        if k in ('qi','y'):continue
        z=a[k]
        p=z.argmax(-1)
        ok=p==y
        nm[k]=ok.reshape(3,blocks,-1).mean(2)
        for j,s in enumerate([11,23,47,'mean']):
            sl=slice(j,j+1) if j<3 else slice(None)
            for label,mask in [('all',np.ones_like(known)),('overlap',overlap),('no_overlap',~overlap)]:
                if not mask.any():continue
                rows.append(dict(context=cond,model=k,seed=s,subset=label,items=mask.sum()//5,exact=ok[sl][:,mask].mean(),known=ok[sl][:,known&mask].mean(),unknown=ok[sl][:,~known&mask].mean(),reject=(p[sl][:,known&mask]==4).mean(),forced=(z[sl,:,:,:4].argmax(-1)==y)[:,known&mask].mean()))
    for ph in ('query','idle'):
        k=f'rec_{ph}_4'
        for ref in [f'rec_{ph}_0',f'ff_{ph}_4','delta_query_raw','delta_query_0','gru_query_0']:
            contrast(cond,k,ref,nm[k]-nm[ref])
    scores[cond]=nm
for k,d in scores['mixed'].items():contrast('mixed',k,'within',d-scores['within'][k])
save('oss_scores.csv',rows);save('oss_effects.csv',effects)
