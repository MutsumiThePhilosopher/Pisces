"""Paired heldout G12 final multi vs single query supervision, no retuning."""
import json,hashlib
from pathlib import Path
import numpy as np
from summarize_g12 import ci,conv
p=Path("results/confirm_g12")
multi={s:json.loads((p/f"B5-s{s}.json").read_text()) for s in (11,23,47)}
single={s:json.loads((p/f"single-s{s}.json").read_text()) for s in (11,23,47)}
out={}
for j,c in enumerate(multi[11]["conditions"]):
    name=c["condition"];delta=[];m=[];s=[]
    for seed in multi:
        aa=multi[seed]["conditions"][j];bb=single[seed]["conditions"][j]
        assert aa["condition"]==bb["condition"]==name
        ar=aa["raw"];br=bb["raw"]
        assert [(r["world"],r["gold"]) for r in ar]==[(r["world"],r["gold"]) for r in br]
        av=np.array([conv(r) for r in ar]);bv=np.array([conv(r) for r in br]);delta.append(av-bv);m.append(float(av.mean()));s.append(float(bv.mean()))
    dd=np.array(delta)
    out[name]={"multi_seed":m,"single_seed":s,"multi_minus_single_seed":dd.mean(1).tolist(),"mean_delta":float(dd.mean()),"paired_world_ci_10k":ci(dd.mean(0))}
res={"scope":"exact identical heldout worlds/weights frozen independently, 1 vs 4 supervised questions/world with same training update count; does not isolate number of labels from optimization benefit","result":out}
(p/"SUPERVISION_COMPARISON.json").write_text(json.dumps(res,indent=2))
print(json.dumps(out,indent=2))
