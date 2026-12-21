"""Matched D01 development context-write vs x-only comparison and changed stratum."""
import argparse,json
from pathlib import Path
import numpy as np
from summarize_cohorts import sha,paired_diff
p=argparse.ArgumentParser();p.add_argument('--address',choices=('original','role'),default='original');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
def read_json_preserve_raw(path):
    # An escaping typo in the locked first runner writes final literal backslash-n.
    # Strip exactly that terminator only for analysis; the raw byte/hash stays fixed.
    text=path.read_text()
    if text.endswith(chr(92)+"n"):text=text[:-2]
    return json.loads(text)
data={};out={'scope':'D01-only development; no independent confirmation','address':a.address,'runs':{}}
for mode in ('state','x_control'):
  d=Path(f'results/context-d01-{a.address}-{mode}-2k-s11')
  m=read_json_preserve_raw(d/'manifest.json');assert m['actual_steps']==2000 and m['weights_sha256']==sha(d/'weights.npz')
  v=read_json_preserve_raw(d/'develop.json');assert not any(k.startswith(('D02','D03','TRANSFER','F05_COMB','F05_DEPTH')) for k in v)
  c=read_json_preserve_raw(d/'context_ablation.json');data[mode]=(m,c)
  out['runs'][mode]={'weights_sha256':m['weights_sha256'],'base_F02':v['F02_4_0']['scores']['K0']['accuracy'],
    'base_F04_32':v['F04_4_32']['scores']['K0']['accuracy'],'F05':v['F05_4_0']['scores']['K0']['accuracy'],
    'F07':v['F07_4_0']['scores']['K0']['accuracy'],'D01':v['D01_4_0']['scores']['K0']['accuracy'],
    'cpu_s':m['train_cpu_s'],'peak_rss_kib':m['maxrss_kib'],'context_resources':m['context_resources'],
    'context_ablations':{k:{x:z for x,z in cond.items() if x!='prediction'} for k,cond in c['conditions'].items()}}
sm,sc=data['state'];xm,xc=data['x_control']
assert sm['data_digest']==xm['data_digest'] and sm['source_sha256']==xm['source_sha256']
for f in ('labels','seed_list','acted_mask','changed_mask','initial_labels'):assert sc[f]==xc[f]
for f in ('context_parameters','extra_dense_value_candidate_read_macs','extra_value_candidate_linear_macs','extra_persistent_bytes'):assert sm['context_resources'][f]==xm['context_resources'][f]
y=np.asarray(sc['labels']);changed=np.asarray(sc['changed_mask']);acted=np.asarray(sc['acted_mask'])
out['changed_n']=int(changed.sum());out['acted_n']=int(acted.sum());out['paired']={}
def cmp(p,q):
  p=np.asarray(p)==y;q=np.asarray(q)==y
  d={}
  for key,mask in [('all',np.ones(y.shape,bool)),('changed',changed),('acted',acted),('unacted',~acted)]:
    n=mask.sum(1);ok=n>0;pa=(p*mask).sum(1)[ok]/n[ok];qa=(q*mask).sum(1)[ok]/n[ok]
    d[key]=paired_diff([pa.tolist()],[qa.tolist()])
  return d
p=sc['conditions']['intact']['prediction']
out['paired']['state_minus_x_control']=cmp(p,xc['conditions']['intact']['prediction'])
for k in ('zero','swap','x_control'):
 out['paired']['state_intact_minus_'+k]=cmp(p,sc['conditions'][k]['prediction'])
a.out.write_text(json.dumps(out,indent=2)+'\n')
for k,r in out['runs'].items():print(k,'D01',r['D01'],'intact',r['context_ablations']['intact'],'base',r['base_F02'],r['base_F04_32'])
