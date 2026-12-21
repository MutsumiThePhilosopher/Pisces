"""In-family F05 only; fixed query order by data contract j%3+1."""
from pathlib import Path
import json,numpy as np
out={}
for address in ('original','role'):
 for label in ('value_control','identity'):
  name=f'{address}-{label}';p=Path(f'results/role-edge-{name}-2k-s11/develop.json')
  if not p.exists():continue
  d=json.loads(p.read_text())['F05_4_0']
  mask=np.array([[bool(t['distinguishing']) for t in row] for row in d['strata']])
  y=np.asarray(d['scores']['K0']['labels'])
  assert y.shape[-1]==4
  for j in (0,3):assert not mask[:,j].any()
  scores={}
  for k in ('K0','K1','K4','K8'):
   z=np.asarray(d['scores'][k]['predictions']);ok=z==y
   scores[k]={'hop1':float(ok[:,[0,3]].mean()),'hop2':float(ok[:,1].mean()),'hop3':float(ok[:,2].mean()),
               'anti_shortcut':float(ok[mask].mean()),'anti_n':int(mask.sum()),
               'overall':float(ok.mean())}
  out[name]=scores
Path('deliberation/role_hop_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
for k,v in out.items():print(k,{x:{y:round(z*100,1) if y!='anti_n' else z for y,z in s.items()} for x,s in v.items() if x in ('K0','K8')})
