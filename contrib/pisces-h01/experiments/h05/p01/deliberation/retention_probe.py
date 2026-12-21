"""Development-only mixed-record interference diagnostic.

Compare same current VALUE question before and after unrelated LINK/RULE
records are inserted, and same RULE query before/after TRANSITION observations.
Expected targets from visible-only evaluator, never passed to neural core.
"""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import load_core,encode_history,replicate_state
from models.deliberation import load_deliberation
from models.deliberation_role import load_core as load_role
from p01_data import sample_history,oracle
from p01_schema import query,decode_event
from deliberation.run import bootstrap_difference

def read(model,s,qs,mode,k=0):
    q=torch.from_numpy(np.stack(qs))
    m=replicate_state(s,len(q))
    if mode=="core":
        return model.readout_tensor(m,q)
    return model.readout_tensor(m,q,k)

def run(model,mode,n=128,k=0):
    results={}
    with torch.no_grad():
        for task,family in (("value_after_links","F05"),("value_after_rules","D02"),
                            ("rules_after_transitions","D02")):
            records=[]
            for seed in range(29_000_000,29_000_000+n):
                h,_=sample_history("dev",seed,family,entities=4)
                ops=[decode_event(e)["op"] for e in h.events]
                initial=next(i for i,z in enumerate(ops) if z!="SET")
                if task=="value_after_links":
                    before,after=h.events[:initial],h.events
                elif task=="value_after_rules":
                    end=next(i for i,z in enumerate(ops) if z=="TRANSITION")
                    before,after=h.events[:initial],h.events[:end]
                else:
                    first_transition=next(i for i,z in enumerate(ops) if z=="TRANSITION")
                    before,after=h.events[:first_transition],h.events
                # Both histories encoded before generating fixed current questions.
                foundation=model if mode=="core" else model.foundation
                sb=encode_history(foundation,torch.from_numpy(before[None].copy()))
                sa=encode_history(foundation,torch.from_numpy(after[None].copy()))
                if task.startswith("value"):
                    qs=[query("VALUE",int(e)) for e in h.entities]
                else:
                    qs=[query("RULE",actions=(a,)) for a in range(4)]
                truth_before=np.asarray([oracle(before,q,h.nvalues) for q in qs])
                truth_after=np.asarray([oracle(after,q,h.nvalues) for q in qs])
                if not np.array_equal(truth_before,truth_after):
                    raise ValueError("probe target was changed by insertion")
                lb=read(model,sb,qs,mode,k);la=read(model,sa,qs,mode,k)
                pb=lb.argmax(-1).numpy();pa=la.argmax(-1).numpy()
                records.append({"world":h.world,"before_events":len(before),"after_events":len(after),
                    "truth":truth_before.tolist(),"before_predictions":pb.tolist(),"after_predictions":pa.tolist(),
                    "before_accuracy":float(np.mean(pb==truth_before)),"after_accuracy":float(np.mean(pa==truth_after)),
                    "both_correct":float(np.mean((pb==truth_before)&(pa==truth_after))),
                    "before_logits":lb.tolist(),"after_logits":la.tolist()})
            a=[r["after_accuracy"] for r in records];b=[r["before_accuracy"] for r in records]
            results[task]={"worlds":n,"before_accuracy":float(np.mean(b)),"after_accuracy":float(np.mean(a)),
                           "paired_after_minus_before":bootstrap_difference(a,b),
                           "both_correct":float(np.mean([r["both_correct"] for r in records])),
                           "records":records}
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint",type=Path);p.add_argument("--mode",choices=("core","delib","role"),default="core")
    p.add_argument("--k",type=int,choices=(0,4,8),default=0);p.add_argument("--worlds",type=int,default=64);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if not 1<=a.worlds<=512 or (a.mode=="core" and a.k):raise ValueError("probe config")
    torch.set_num_threads(1)
    model=load_core(a.checkpoint) if a.mode=="core" else (load_role(a.checkpoint) if a.mode=="role" else load_deliberation(a.checkpoint))
    r=run(model,a.mode,a.worlds,a.k)
    out={"scope":"development only, not independent confirmation", "weights_sha256":hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
         "mode":a.mode,"k":a.k,"results":r}
    a.out.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:{x:v for x,v in q.items() if x!="records"} for k,q in r.items()},indent=2))
