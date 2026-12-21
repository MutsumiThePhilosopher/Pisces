"""Fixed development-only old cohort D01 strata; no new training or blind data."""
import json,torch,numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train.foundation import sample_batch,encode,query_batch,Config
from models.deliberation import load_deliberation
from deliberation.run import current_q,batch_read,sha
from p01_schema import decode_event
from p01_data import oracle
torch.set_num_threads(1)
out={}
for seed in (11,23,47):
 p=Path(f'results/deliberation-query-recurrent-2k-s{seed}/weights.npz')
 m=load_deliberation(p)
 rows,x,mask=sample_batch('dev',range(99100000,99100064),Config('D01',4))
 with torch.no_grad():
  s=encode(m.foundation,x,mask);q,y,_=query_batch(rows,[v+1020000 for v in range(99100000,99100064)],4)
  y=y.numpy();old=[];act=[]
  for i,(h,_) in enumerate(rows):
   ev=[decode_event(e) for e in h.events];first=next(j for j,e in enumerate(ev) if e['op']=='TRANSITION')
   old.append([oracle(h.events[:first],v.numpy(),h.nvalues) for v in q[i]])
   ents={e['entity'] for e in ev if e['op']=='TRANSITION'}
   act.append([int(v[4:20].argmax()) in ents for v in q[i]])
  old=np.asarray(old);act=np.asarray(act);chg=y!=old;r=current_q(m,s,q)
  sc={}
  for k in (0,8):
   pred=batch_read(m,m.think(r,k),q).argmax(-1).numpy();ok=pred==y
   sc[f'K{k}']={'all_accuracy':float(ok.mean()),'acted_accuracy':float(ok[act].mean()),'unacted_accuracy':float(ok[~act].mean()),'changed_accuracy':float(ok[chg].mean()),'old_on_changed':float((pred[chg]==old[chg]).mean()),'predictions':pred.tolist()}
  out[str(seed)]={'weights_sha256':sha(p),'acted_n':int(act.sum()),'changed_n':int(chg.sum()),'conditions':sc,'labels':y.tolist(),'old_labels':old.tolist(),'acted':act.tolist(),'changed':chg.tolist()}
Path('deliberation/context_D01_original_cohort_diagnostic_repro.json').write_text(json.dumps(out,indent=2)+'\n')
for seed,a in out.items():print(seed,{k:{x:round(v*100,1) for x,v in s.items() if x!='predictions'} for k,s in a['conditions'].items()})
