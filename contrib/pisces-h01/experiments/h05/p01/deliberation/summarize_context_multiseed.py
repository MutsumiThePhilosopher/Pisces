"""Frozen D01 development multi-seed comparison; no confirmation data."""
import argparse,json
from pathlib import Path
import numpy as np
from summarize_cohorts import dist,paired_diff
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
sco={}
for s in (11,23,47):
 pair={}
 for mode in ('state','x_control'):
  d=Path(f'results/context-d01-original-{mode}-2k-s{s}')/'normalized_json'
  if not (d/'develop.json').exists():
   if not a.allow_partial:raise ValueError(f'missing {s}/{mode}')
   continue
  m=json.loads((d/'manifest.json').read_text());v=json.loads((d/'develop.json').read_text());c=json.loads((d/'context_ablation.json').read_text())
  assert m['actual_steps']==2000
  pair[mode]=(m,v,c)
 if len(pair)==2:sco[s]=pair
if not sco:raise ValueError("no pair")
out={'scope':'development; no G12 D01 independent confirmation','seeds':list(sco),'mean':{},'paired':{}}
for mode in ('state','x_control'):
 rr=[]
 for seed,x in sco.items():
   m,v,c=x[mode]
   rr.append({'seed':seed,'D01_dev':v['D01_4_0']['scores']['K0']['accuracy'],'base_F02':v['F02_4_0']['scores']['K0']['accuracy'],
              'base_F04_32':v['F04_4_32']['scores']['K0']['accuracy'],'F05':v['F05_4_0']['scores']['K0']['accuracy'],
              'F07':v['F07_4_0']['scores']['K0']['accuracy'],'train_CPU_s':m['train_cpu_s'],'peak_RSS_kib':m['maxrss_kib'],
              **{f"{case}_{metric}":v2 for case,cond in c['conditions'].items() for metric,v2 in cond.items() if metric!='prediction'}})
 out['mean'][mode]={'per_seed':rr,'dist':{k:dist([x[k] for x in rr]) for k in rr[0] if k!='seed'}}
for label,source,cond in [('state_minus_x_control','x_control','intact'),('state_intact_minus_zero','state','zero'),
                          ('state_intact_minus_swap','state','swap'),('state_intact_minus_x_override','state','x_control')]:
 parts={}
 for stratum in ('all','changed','acted','unacted'):
   pa=[];qa=[]
   for seed,x in sco.items():
     m,_,c=x['state'];m1,_,other=x[source]
     assert m['data_digest']==m1['data_digest']
     for f in ('seed_list','labels','changed_mask','acted_mask'):assert c[f]==other[f]
     y=np.asarray(c['labels']);p0=np.asarray(c['conditions']['intact']['prediction'])==y;q0=np.asarray(other['conditions'][cond]['prediction'])==y
     masks={'all':np.ones(y.shape,bool),'changed':np.asarray(c['changed_mask']),'acted':np.asarray(c['acted_mask']),'unacted':~np.asarray(c['acted_mask'])}
     mask=masks[stratum];n=mask.sum(1);keep=n>0
     pa.append((p0*mask).sum(1)[keep]/n[keep]);qa.append((q0*mask).sum(1)[keep]/n[keep])
   assert len(set(map(len,pa)))==len(set(map(len,qa)))==1
   parts[stratum]=paired_diff(pa,qa)
 out['paired'][label]=parts
a.out.write_text(json.dumps(out,indent=2)+chr(10))
for mode,z in out['mean'].items():print(mode,{k:round(v['mean']*100,2) for k,v in z['dist'].items() if k in ('D01_dev','F05','base_F02','base_F04_32','intact_accuracy','intact_changed_accuracy','intact_acted_accuracy')})
for k,v in out['paired'].items():print(k,'all',round(v['all']['mean']*100,2),'changed',round(v['changed']['mean']*100,2))
