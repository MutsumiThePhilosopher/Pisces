"""Mixed record retention, context-write candidate, dev only."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from models.deliberation_context import load_core
from deliberation.retention_probe import run
from deliberation.run import sha
p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--worlds',type=int,default=64);a=p.parse_args()
torch.set_num_threads(1);m=load_core(a.checkpoint);out={'scope':'development_only','checkpoint_sha256':sha(a.checkpoint),'results':run(m,'delib',a.worlds,0)}
a.out.write_text(json.dumps(out,indent=2)+chr(10))
print({k:(v['before_accuracy'],v['after_accuracy']) for k,v in out['results'].items()})
