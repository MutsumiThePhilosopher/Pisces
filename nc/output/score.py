from pathlib import Path
import itertools,numpy as np,csv
d=np.load('inputs.npz')
groups=d['groups'][d['dev']]
bins=np.unique(groups)
weight=np.array([groups==i for i in bins],float)
weight/=weight.sum(1,keepdims=True)
assert len(weight)==60
draw=np.random.default_rng(710).integers(len(weight),size=(10000,len(weight)))
data=np.load('truth.npz')
def save(name,rows):
    with open(name,'w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def encode(v):
    a=np.abs(v)
    return np.stack([v<0,a//100,a//10%10,a%10],-1)
rows=[];effects=[];den=[];byfun=[]
for group in data.files:
    y=data[group]
    pairs=np.array(list(itertools.permutations(range(len(y)),2)))
    target=y[pairs].transpose(0,2,1)
    expected=encode(target)
    diff=target[:,:,0]!=target[:,:,1]
    count=diff.sum(0)
    for idx,w in zip(bins,weight):den.append(dict(group=group,cluster=idx,n=(w>0).sum(),diverging=count[w>0].sum()))
    def cond(v,mask):return float(v[mask].mean()) if mask.any() else ''
    def clustered(v):
        a=weight@v.sum(0)
        c=weight@count
        return np.divide(a,c,out=np.full_like(a,np.nan),where=c!=0)
    scores={}
    for path in sorted(Path('out').glob(group+'_*.npz')):
        _,kind,seed=path.stem.split('_')
        with np.load(path) as f:
            for tag in f.files:
                if tag=='sample':continue
                pred=f[tag].reshape(expected.shape)
                hit=(pred==expected).all(-1)
                donor=(pred==expected[:,:,::-1]).all(-1)
                single=weight@hit.mean((0,2))
                joint=weight@hit.all(2).mean(0)
                divergent=clustered(hit.all(2)&diff)
                transfer=clustered(donor.all(2)&diff)
                scores.setdefault((kind,tag),[]).append(single)
                rows.append(dict(group=group,kind=kind,seed=seed,arm=tag,single=single.mean(),both=joint.mean(),divergent=np.nanmean(divergent),donor=np.nanmean(transfer),negative=cond(hit,target<0),zero=cond(hit,target==0),hundreds=cond(hit,np.abs(target)>=100)))
                if tag in ['0','4','anonymous']:
                    for fun in range(len(y)):
                        pos,slot=np.where(pairs==fun)
                        byfun.append(dict(group=group,kind=kind,seed=seed,arm=tag,fn=fun,acc=(weight@hit[pos,:,slot].mean(0)).mean()))
    for kind,tick,controls in [('direct','0',[('none','0'),('gru','0')]),('rec','4',[('rec','0'),('ff','4'),('direct','0'),('gru','0')]),('recidle','4',[('recidle','0'),('ffidle','4'),('direct','0'),('gru','0')])]:
        for ctrl,u in controls:
            delta=np.stack(scores[kind,tick])-np.stack(scores[ctrl,u])
            lo,hi=np.quantile(delta.mean(0)[draw].mean(1),[.0125,.9875])
            effects.append(dict(group=group,kind=kind,tick=tick,control=ctrl,step=u,gain=delta.mean(),worst=delta.mean(1).min(),lo=lo,hi=hi))
    for kind,tick in scores:
        if tick not in ['0','4','anonymous'] or tick=='anonymous' and kind!='direct':continue
        sel=[r for r in rows if (r['group'],r['kind'],r['arm'])==(group,kind,tick)]
        print(group,kind,tick,*np.round(100*np.mean([[r['single'],r['both'],r['divergent']] for r in sel],0),2))
for name,r in [('metrics',rows),('effects',effects),('counts',den),('functions',byfun)]:save(name+'.csv',r)
