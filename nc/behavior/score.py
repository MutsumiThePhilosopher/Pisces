from pathlib import Path
import numpy as np,csv,json,gzip
def save(name,rows):
    with open(name,'w') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0])
        wr.writeheader();wr.writerows(rows)
base=np.load('out/both.npz')
y,donor=base['y'],base['donor']
assert (y[donor]!=y).all()
known=y!=4
rows=[];scores={};effects=[]
for name in ['both','prose','call','removed']:
    with np.load('out/'+name+'.npz') as a:assert all(np.array_equal(a[k],base[k]) for k in a)
    for path in sorted(Path('out').glob(name+'_*.npz')):
        _,s,k,phase=path.stem.split('_')
        with np.load(path) as a:
            for ctrl in a.files:
                z=a[ctrl]
                assert np.isfinite(z).all()
                d=z.argmax(-1)
                hit=d==y
                tag=k+'_'+phase+'_'+ctrl
                scores.setdefault((name,tag),{})[int(s)]=hit.reshape(-1,25).mean(1)
                rows.append(dict(condition=name,model=tag,seed=s,exact=hit.mean(),known=hit[known].mean(),reject=hit[~known].mean(),false_reject=(d[known]==4).mean(),donor=(d==y[donor]).mean()))
save('metrics.csv',rows)
def get(name,tag):
    return np.stack([scores[name,tag][s] for s in [11,23,47]])
draw=np.random.default_rng(710).integers(47,size=(10000,47))
def test(tag,name,comp):
    diff=get('both',tag)-get(name,comp)
    lo,hi=np.quantile(diff.mean(0)[draw].mean(1),[.00625,.99375])
    effects.append(dict(model=tag,condition=name,comparison=comp,delta=diff.mean(),worst=diff.mean(1).min(),lo=lo,hi=hi,passed=int(diff.mean(1).min()>=.05 and lo>0)))
test('rec_query_4','prose','rec_query_4')
for ph in ('query','idle'):
    tag='rec_'+ph+'_4'
    for comp in ['rec_'+ph+'_0','ff_'+ph+'_4']+[k+'_query_0' for k in ['delta','random','none','pool','gru']]+['delta_query_raw','delta_query_cos']:
        test(tag,'both',comp)
save('effects.csv',effects)
agg=[]
for name,tag in scores:
    sub=[r for r in rows if r['condition']==name and r['model']==tag]
    agg.append(dict(condition=name,model=tag,**{k:np.mean([r[k] for r in sub]) for k in list(sub[0])[3:]}))
save('summary.csv',agg)
print('condition prose call both removed')
for tag in ['rec_query_0','rec_query_4','ff_query_4','rec_idle_0','rec_idle_4','ff_idle_4','delta_query_raw','delta_query_cos','delta_query_0','gru_query_0','random_query_0','pool_query_0','none_query_0']:
    print(tag,*[round(100*get(name,tag).mean(),2) for name in ('prose','call','both','removed')])
checks=[]
for p in sorted(Path('reads').glob('*.gz')):
    d=json.load(gzip.open(p))
    tr=d['trace'];z=np.array(tr['result']['logits'])
    assert tr['sealed']['sealed_wall_ns']<=d['generated'] and tr['query_after_seal']
    checks.append(max(abs(z-d['ref'])))
assert len(checks)==6
print('sealed',checks)

