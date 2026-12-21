"""Evaluator-only direct edge identity auxiliary decoder diagnostic.
No output from this extra head reaches formal cognition or recurrent query path.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.deliberation import load_deliberation
from models.deliberation_role import load_core as load_role
from train.foundation import sample_batch,encode,Config
from p01_schema import QUERY_DIM
from deliberation.run import current_q,sha
from deliberation.run_edge_aux import edge_questions,aux_logits
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=128);a=p.parse_args()
torch.set_num_threads(1)
m=json.loads((a.run/'manifest.json').read_text());assert m['weights_sha256']==sha(a.run/'weights.npz') and m['aux_sha256']==sha(a.run/'aux.latest.npz')
mode=m['args']['address'];label=m['args']['edge_label']
model=(load_role if mode=='role' else load_deliberation)(a.run/'weights.npz')
head=nn.Linear(model.hidden+QUERY_DIM+2,17)
with np.load(a.run/'aux.latest.npz',allow_pickle=False) as z:
 head.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in ('weight','bias')})
with torch.no_grad():
 ids=list(range(105_100_000,105_100_000+a.n))
 rows,x,mask=sample_batch('dev',ids,Config('F05',4))
 s=encode(model.foundation,x,mask)
 q,y=edge_questions(rows,[v+10200 for v in ids],2,label)
 states={'intact':s,'zero':{k:torch.zeros_like(v) for k,v in s.items()},'swap':{k:v.roll(1,0) for k,v in s.items()}}
 # swap donor may omit query entity, so gold donor label need not match;
 # this only tests sensitivity to destroying actual history pairing.
 pred={k:aux_logits(head,current_q(model,v,q),q).argmax(-1) for k,v in states.items()}
 result={'scope':'development auxiliary-only readout, not deployed','weights_sha256':m['weights_sha256'],'aux_sha256':m['aux_sha256'],
  'mode':mode,'label_kind':label,'n_worlds':a.n,'labels':y.tolist(),'predictions':{k:v.tolist() for k,v in pred.items()},
  'accuracy':{k:float((v==y).float().mean()) for k,v in pred.items()},
  'changed_from_intact':{k:float((v!=pred['intact']).float().mean()) for k,v in pred.items()}}
a.out.write_text(json.dumps(result,indent=2)+'\n');print(result['accuracy'],result['changed_from_intact'])
