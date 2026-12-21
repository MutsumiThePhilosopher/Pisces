"""Three-arm 600-step dynamics development feasibility; no G3/G4 inference."""
import argparse,json
from pathlib import Path
from summarize_cohorts import sha,paired_diff
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
runs={}
for kind in ('shallow','recurrent','ff'):
 d=Path(f'results/context-composite-query-feasibility-{kind}-600-s47')
 if not (d/'manifest.json').exists():
  if a.allow_partial:continue
  raise ValueError(f'missing {kind}')
 m=json.loads((d/'manifest.json').read_text());v=json.loads((d/'develop.json').read_text())
 assert m['actual_steps']==600 and sha(d/'weights.npz')==m['weights_sha256']
 assert not any(k.startswith(('TRANSFER','F05_COMB','F05_DEPTH','D02_RULE','D03_COMB')) for k in v)
 runs[kind]=(m,v)
out={'scope':'600step single-seed in-family feasibility, formal G3/G4 repair NOT_RUN','variants':{},'paired':{}}
ref=next(iter(runs.values()))[0]
for mode,(m,v) in runs.items():
 assert m['foundation_sha256']==ref['foundation_sha256'] and m['gate_sha256']==ref['gate_sha256'] and m['data_digest']==ref['data_digest']
 primary='K0' if mode=='shallow' else 'K8'
 keys=('F02_4_0','F04_4_32','F05_4_0','D01_4_0','D02_4_0','D03_4_0','F07_4_0')
 out['variants'][mode]={'weight_sha256':m['weights_sha256'],'CPU_s':m['train_cpu_s'],'RSS_kib':m['peak_rss_kib'],'resources':m['model_resources'],
   'compute':m['actual_query_compute'],'accuracy':{f:{k:s['accuracy'] for k,s in v[f]['scores'].items()} for f in keys}}
if 'recurrent' in runs:
 rec=runs['recurrent'][1]
 for f in ('D02_4_0','D03_4_0','D01_4_0','F05_4_0'):
  r=rec[f];rs=r['scores']
  dif={'K8_minus_K0':paired_diff([rs['K8']['world_accuracy']],[rs['K0']['world_accuracy']])}
  for mode in ('shallow','ff'):
   if mode not in runs:continue
   v=runs[mode][1][f];assert r['dataset_hash']==v['dataset_hash'] and r['world_ids']==v['world_ids']
   dif['K8_minus_'+mode]=paired_diff([rs['K8']['world_accuracy']],[v['scores']['K0' if mode=='shallow' else 'K8']['world_accuracy']])
  for k in ('K8_frozen_workspace','K8_clear_workspace_readout','K8_shuffle_workspace_readout','K8_zero_persistent','K8_swap_persistent'):
   if k in rs:dif['K8_minus_'+k]=paired_diff([rs['K8']['world_accuracy']],[rs[k]['world_accuracy']])
  out['paired'][f]=dif
a.out.write_text(json.dumps(out,indent=2)+chr(10))
for mode,x in out['variants'].items():print(mode,{f:{k:round(s*100,2) for k,s in v.items() if k in ('K0','K8')} for f,v in x['accuracy'].items()})
