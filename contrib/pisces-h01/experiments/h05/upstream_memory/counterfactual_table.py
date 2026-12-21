"""Read confirmation raw pairs; quantify fixed query/history change conditional on answer difference."""
import argparse,collections,json,statistics
from pathlib import Path
import numpy as np
arg=argparse.ArgumentParser();arg.add_argument('directory',type=Path);arg.add_argument('--out',type=Path,required=True);a=arg.parse_args()
rows=[]
for p in sorted(a.directory.glob('*.pairs.npz')):
 if not p.name.startswith(('cmm_full_','plastic_full_')):continue
 with np.load(p,allow_pickle=False) as data:
  for k in data.files:
   if not k.endswith('/full'):continue
   split=k.split('/')[0]; base=data[k]; swapped=data[split+'/swap_state']
   mask=base[:,1]!=base[:,2]
   n=int(mask.sum()); normal=base[mask,0]; other=swapped[mask,0]
   gold=base[mask,1]; donor=base[mask,2]
   rows.append({'run':p.name,'split':split,'same_input_different_answer_n':n,
      'normal_gold_hits':int((normal==gold).sum()),'swapped_gold_hits':int((other==gold).sum()),
      'swapped_donor_hits':int((other==donor).sum()),
      'normal_donor_hits':int((normal==donor).sum()),
      'prediction_changed':int((normal!=other).sum())})
a.out.write_text(json.dumps(rows,indent=2));print(len(rows),'seed/split paired cases' )
