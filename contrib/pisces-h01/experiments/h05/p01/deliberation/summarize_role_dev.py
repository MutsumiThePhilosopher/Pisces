"""Fixed 2×2 development repair readout; no confirm/test-family input."""
import argparse,json
from pathlib import Path
from summarize_cohorts import sha,paired_diff
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
out={'scope':'in-family 2x2 development, not confirmatory','runs':{},'paired_F05':{}}
devs={};mans={}
for address in ('original','role'):
 for label in ('value_control','identity'):
  name=f'{address}-{label}'
  d=Path(f'results/role-edge-{name}-2k-s11')
  if not all((d/x).exists() for x in ('develop.json','manifest.json','aux_dev.json','retention_K0.json','record_alignment.json')):
   if a.allow_partial:continue
   raise ValueError(f'missing {name}')
  m=json.loads((d/'manifest.json').read_text());assert m['total_steps']==2000 and sha(d/'weights.npz')==m['weights_sha256']
  raw=json.loads((d/'develop.json').read_text());assert not any(k.startswith(('F05_COMB','F05_DEPTH','D02_RULE','D03_COMB','TRANSFER')) for k in raw)
  mans[name]=m;devs[name]=raw
  ar=json.loads((d/'record_alignment.json').read_text())
  aux=json.loads((d/'aux_dev.json').read_text())
  retain=json.loads((d/'retention_K0.json').read_text())['results']
  out['runs'][name]={'weight_sha256':m['weights_sha256'],'source':m['source_sha256'],'cpu_s':m['train_cpu_s'],'peak_rss_kib':m['maxrss_kib'],
      'aux_label':label,'aux_accuracy':aux['accuracy'],'aux_n':len(aux['labels'])*len(aux['labels'][0]),
      'resource':m['resources'],'F05':{c:raw['F05_4_0']['scores'][c]['accuracy'] for c in ('K0','K1','K4','K8')},
      'D01':{c:raw['D01_4_0']['scores'][c]['accuracy'] for c in ('K0','K8')},
      'D03':{c:raw['D03_4_0']['scores'][c]['accuracy'] for c in ('K0','K8')},
      'base_f02':raw['F02_4_0']['scores']['K0']['accuracy'],'base_f04_32':raw['F04_4_32']['scores']['K0']['accuracy'],
      'attr_link_key_cos':ar['cosine_distributions']['same_entity_attr_link']['mean'],
      'distinct_relation_key_cos':ar['cosine_distributions']['same_entity_diff_relation']['mean'],
      'true_path_read_counts':{k:v for k,v in ar['counts'].items() if k in ('F05_k0','F05_k4','F05_k8')},
      'retention':{k:{x:v for x,v in q.items() if x!='records'} for k,q in retain.items()}}
if mans:
 ref=next(iter(mans.values()))
 for m in mans.values():
  assert m['main_data_digest']==ref['main_data_digest'] and m['aux_input_digest']==ref['aux_input_digest']
  assert m['source_sha256']==ref['source_sha256']
 for name,x in devs.items():
  v=x['F05_4_0'];out['paired_F05'][name+' K8-K0']=paired_diff([v['scores']['K8']['world_accuracy']],[v['scores']['K0']['world_accuracy']])
 for x,y in (('role-identity','original-identity'),('role-identity','role-value_control'),('original-identity','original-value_control'),('role-value_control','original-value_control')):
  if x not in devs or y not in devs:continue
  vx=devs[x]['F05_4_0'];vy=devs[y]['F05_4_0']
  assert vx['dataset_hash']==vy['dataset_hash'] and vx['world_ids']==vy['world_ids']
  out['paired_F05'][x+' minus '+y]=paired_diff([vx['scores']['K8']['world_accuracy']],[vy['scores']['K8']['world_accuracy']])
a.out.write_text(json.dumps(out,indent=2)+'\n')
for name,r in out['runs'].items():print(name,'F05',r['F05'],'aux',r['aux_accuracy'],'key_cos',r['distinct_relation_key_cos'],'VALUE retention',r['retention']['value_after_links']['after_accuracy'])
