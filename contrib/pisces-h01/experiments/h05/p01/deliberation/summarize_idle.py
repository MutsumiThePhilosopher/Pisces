"""Summarize actual independently manipulated elapsed/tick controls, dev only."""
import argparse,json
from pathlib import Path
from summarize_cohorts import dist,paired_diff,sha
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
cohort=[]
for seed in (11,23,47):
  d=Path(f'results/deliberation-idle-2k-s{seed}')
  if not (d/'develop.json').exists():
    if not a.allow_partial:raise ValueError(f'missing {seed}')
    continue
  m=json.loads((d/'manifest.json').read_text());assert m['training_steps']==2000 and sha(d/'weights.npz')==m['weights_sha256']
  r=json.loads((d/'develop.json').read_text())
  cohort.append((seed,r,m['weights_sha256']))
o={'scope':'development_only','seeds':[s for s,*_ in cohort],'seed_weight_sha256':[sha for _,_,sha in cohort],'configs':{}}
for key in cohort[0][1]:
  rows=[r[key] for _,r,_ in cohort]
  for x in rows[1:]:assert x['dataset_hash']==rows[0]['dataset_hash'] and x['world_ids']==rows[0]['world_ids']
  scores={}
  for cond in rows[0]['scores']:
    cc=[x['scores'][cond] for x in rows]
    base=[x['scores']['elapsed16_K0'] for x in rows]
    scores[cond]={'accuracy':dist([x['accuracy'] for x in cc]),'nll':dist([x['nll'] for x in cc]),
      'vs_fixed_elapsed_K0':paired_diff([x['world_accuracy'] for x in cc],[x['world_accuracy'] for x in base])}
  o['configs'][key]={'scores':scores,'state_drift_squared_by_batch_and_seed':[x['extra'] for x in rows]}
a.out.write_text(json.dumps(o,indent=2)+'\n')
for key in ('F02_4_0','F05_4_0','D01_4_0','D02_4_0','D03_4_0'):
  print(key,{k:round(v['accuracy']['mean']*100,2) for k,v in o['configs'][key]['scores'].items() if k in ('elapsed16_K0','elapsed16_K4','elapsed16_K8','elapsed16_frozen_K4','elapsed16_clock_only')})
