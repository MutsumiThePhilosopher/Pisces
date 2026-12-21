"""Diagnostic of learned numerical address geometry, no task/holdout evaluation."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from p01_schema import event,query
from numpy_backup.matrix import Matrix,norm
def metrics(m):
  e=np.stack([event('SET',i,value=v,elapsed=1) for i in range(16) for v in range(4)])
  k=norm(e@m.p['ke'])[0].reshape(16,4,-1);q=norm(np.stack([query('VALUE',i) for i in range(16)])@m.p['qe'])[0]
  kmean=norm(k.mean(1))[0];gram=kmean@kmean.T;match=np.einsum('ik,ivk->iv',q,k);diff=(q@kmean.T)[~np.eye(16,dtype=bool)]
  return {'within_entity_event_cosine':float(np.mean(np.einsum('ivk,iwk->ivw',k,k))), 'cross_entity_mean_abs_cosine':float(np.abs(gram[~np.eye(16,dtype=bool)]).mean()),'query_correct_key_abs_cosine':float(np.abs(match).mean()),'query_other_key_abs_cosine':float(np.abs(diff).mean()),'entity_key_singular_values':np.linalg.svd(kmean,compute_uv=False).tolist()}
rows=[]
for c in json.loads((ROOT/'prereg/numpy_B5_freeze.json').read_text())['candidates']:
 m=Matrix(seed=c['seed']);random=metrics(m);p=ROOT/c['path'];a=np.load(p,allow_pickle=False);m.p={k:a[k].copy() for k in m.p};rows.append({'seed':c['seed'],'random':random,'trained':metrics(m)})
(ROOT/'results'/'numpy_key_geometry.json').write_text(json.dumps(rows,indent=2));print([{ 'seed':r['seed'],'random_cross':r['random']['cross_entity_mean_abs_cosine'],'learned_cross':r['trained']['cross_entity_mean_abs_cosine'],'random_match':r['random']['query_correct_key_abs_cosine'],'trained_match':r['trained']['query_correct_key_abs_cosine'],'other':r['trained']['query_other_key_abs_cosine']} for r in rows])
