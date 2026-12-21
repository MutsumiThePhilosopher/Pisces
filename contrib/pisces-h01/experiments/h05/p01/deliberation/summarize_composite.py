"""Fixed weak seed47 composite 4k development pair; same exact source/data."""
import argparse,json
from pathlib import Path
import numpy as np
from summarize_cohorts import sha,paired_diff
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=47);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
out={'scope':'single seed developmental composite; no blind or full architecture claim','seed':a.seed,'runs':{},'paired':{}}
raw={}
for mode in ('state','x_control'):
 d=Path(f'results/context-composite-role-{mode}-4k-s{a.seed}')
 if not (d/'manifest.json').exists():
  if a.allow_partial:continue
  raise ValueError(f'missing {mode}')
 m=json.loads((d/'manifest.json').read_text());assert m['actual_steps']==4000 and sha(d/'weights.npz')==m['weights_sha256']
 dev=json.loads((d/'develop.json').read_text());c=json.loads((d/'context_ablation.json').read_text())
 rt=json.loads((d/'retention_K0.json').read_text())['results']
 checks=[]
 for step in (1000,2000,3000,4000):
   cp=d/f'checkpoint-step{step}';j=json.loads((cp/'latest.json').read_text())
   assert j['completed_step']==step and j['weights_sha256']==sha(cp/'latest.weights.npz') and j['optimizer_sha256']==sha(cp/'latest.optim.npz')
   d1=json.loads((cp/'dev_D01_causal.json').read_text());mr=json.loads((cp/'dev_mixed_retention.json').read_text())
   checks.append({'step':step,'weights_sha256':j['weights_sha256'],'optimizer_sha256':j['optimizer_sha256'],
                  'D01':{k:{x:v for x,v in t.items() if x!='prediction'} for k,t in d1['conditions'].items()},
                  'mixed_value_after_links':mr['value_after_links']['after_accuracy']})
 out['runs'][mode]={'weights_sha256':m['weights_sha256'],'CPU_s':m['train_cpu_s'],'RSS_kib':m['maxrss_kib'],'source':m['source_sha256'],
     'resources':m['context_resources'],'D01_dev':dev['D01_4_0']['scores']['K0']['accuracy'],
     'F05_dev':dev['F05_4_0']['scores']['K0']['accuracy'],'F07_dev':dev['F07_4_0']['scores']['K0']['accuracy'],
     'base_F02':dev['F02_4_0']['scores']['K0']['accuracy'],'base_F04_32':dev['F04_4_32']['scores']['K0']['accuracy'],
     'D01_actual':{k:{x:v for x,v in t.items() if x!='prediction'} for k,t in c['conditions'].items()},
     'mixed_retention':{k:{x:v for x,v in t.items() if x!='records'} for k,t in rt.items()},
     'checkpoint_curve':checks}
 raw[mode]=(m,c)
if len(raw)==2:
 sm,sc=raw['state'];xm,xc=raw['x_control']
 assert sm['source_sha256']==xm['source_sha256'] and sm['data_digest']==xm['data_digest']
 for k in ('extra_value_candidate_linear_macs','extra_dense_value_candidate_read_macs','context_parameters','extra_persistent_bytes'):
  assert sm['context_resources'][k]==xm['context_resources'][k]
 for f in ('labels','seed_list','changed_mask','acted_mask'):assert sc[f]==xc[f]
 y=np.asarray(sc['labels']);changed=np.asarray(sc['changed_mask']);acted=np.asarray(sc['acted_mask'])
 p0=np.asarray(sc['conditions']['intact']['prediction'])==y
 for name,v,cond in [('state_minus_x_control',xc,'intact'),('state_minus_zero',sc,'zero'),('state_minus_swap',sc,'swap'),('state_minus_x_override',sc,'x_control')]:
  d={};q0=np.asarray(v['conditions'][cond]['prediction'])==y
  for stratum,mask in [('all',np.ones(y.shape,bool)),('changed',changed),('acted',acted),('unacted',~acted)]:
   n=mask.sum(1);keep=n>0
   pa=(p0*mask).sum(1)[keep]/n[keep];qa=(q0*mask).sum(1)[keep]/n[keep]
   d[stratum]=paired_diff([pa],[qa])
  out['paired'][name]=d
a.out.write_text(json.dumps(out,indent=2)+chr(10))
for mode,x in out['runs'].items():print(mode,'D01',x['D01_dev'],'actual changed',x['D01_actual']['intact']['changed_accuracy'],'mixed retain',x['mixed_retention']['value_after_links']['after_accuracy'],'checkpoint curve',[(v['step'],v['D01']['intact']['accuracy'],v['mixed_value_after_links']) for v in x['checkpoint_curve']])
