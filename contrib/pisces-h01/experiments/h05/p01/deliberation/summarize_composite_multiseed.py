"""Multi-seed fixed4k composite development; no blind data."""
import argparse,json
from pathlib import Path
import numpy as np
from summarize_cohorts import dist,paired_diff
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
sco={}
for seed in (11,23,47):
 pair={}
 for mode in ('state','x_control'):
  d=Path(f'results/context-composite-role-{mode}-4k-s{seed}')
  if not all((d/x).exists() for x in ('manifest.json','develop.json','context_ablation.json','retention_K0.json')):
   if not a.allow_partial:raise ValueError(f'missing {seed}/{mode}')
   continue
  m=json.loads((d/'manifest.json').read_text());v=json.loads((d/'develop.json').read_text());c=json.loads((d/'context_ablation.json').read_text());r=json.loads((d/'retention_K0.json').read_text())['results']
  assert m['actual_steps']==4000
  pair[mode]=(m,v,c,r)
 if len(pair)==2:sco[seed]=pair
out={'scope':'composite development matched; no independent confirmation','seeds':list(sco),'variants':{},'paired':{}}
for mode in ('state','x_control'):
 rr=[]
 for seed,x in sco.items():
  m,v,c,r=x[mode]
  rr.append({'seed':seed,'D01':v['D01_4_0']['scores']['K0']['accuracy'],'F05':v['F05_4_0']['scores']['K0']['accuracy'],
   'F07':v['F07_4_0']['scores']['K0']['accuracy'],'basicF02':v['F02_4_0']['scores']['K0']['accuracy'],'basicF04_32':v['F04_4_32']['scores']['K0']['accuracy'],
   'mixed_VALUE_after_LINK':r['value_after_links']['after_accuracy'],'mixed_RULE_after_TRANSITION':r['rules_after_transitions']['after_accuracy'],
   'CPU_s':m['train_cpu_s'],'RSS_kib':m['maxrss_kib'],
   **{f"{case}_{metric}":v2 for case,cond in c['conditions'].items() for metric,v2 in cond.items() if metric!='prediction'}})
 out['variants'][mode]={'per_seed':rr,'dist':{k:dist([x[k] for x in rr]) for k in rr[0] if k!='seed'}}
for label,source,cond in [('state_minus_x_control','x_control','intact'),('state_intact_minus_zero','state','zero'),
                          ('state_intact_minus_swap','state','swap'),('state_intact_minus_x_override','state','x_control')]:
 parts={}
 for stratum in ('all','changed','acted','unacted'):
  pa=[];qa=[]
  for seed,x in sco.items():
   m,_,c,_=x['state'];m1,_,other,_=x[source]
   assert m['data_digest']==m1['data_digest']
   for f in ('seed_list','labels','changed_mask','acted_mask'):assert c[f]==other[f]
   y=np.asarray(c['labels']);z=np.asarray(c['conditions']['intact']['prediction'])==y;q=np.asarray(other['conditions'][cond]['prediction'])==y
   mask={'all':np.ones(y.shape,bool),'changed':np.asarray(c['changed_mask']),'acted':np.asarray(c['acted_mask']),'unacted':~np.asarray(c['acted_mask'])}[stratum]
   n=mask.sum(1);keep=n>0;pa.append((z*mask).sum(1)[keep]/n[keep]);qa.append((q*mask).sum(1)[keep]/n[keep])
  parts[stratum]=paired_diff(pa,qa)
 out['paired'][label]=parts
a.out.write_text(json.dumps(out,indent=2)+chr(10))
for mode,z in out['variants'].items():
 print(mode,[(x['seed'],round(x['D01']*100,2),round(x['intact_changed_accuracy']*100,2),round(x['mixed_VALUE_after_LINK']*100,2)) for x in z['per_seed']])
