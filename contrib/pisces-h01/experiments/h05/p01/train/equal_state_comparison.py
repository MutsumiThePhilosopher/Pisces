"""Descriptive paired development comparisons; no confirm data."""
from pathlib import Path
import json,statistics
import numpy as np
P=Path(__file__).resolve().parents[1]/"results"/"foundation"
SEEDS=(11,23,47)
KINDS=("matrix","matrix8","gru64","lstm32","static64","stateless64","gru256","lstm128")
def main():
    rows={}
    for k in KINDS:
        paths=[P/f"{k}-{s}"/"progress.jsonl" for s in SEEDS]
        if all(x.exists() and (x.parent/"exit.json").exists() for x in paths):
            d=[json.loads(x.read_text().splitlines()[-1]) for x in paths]
            if all(x["step"]==2000 for x in d):rows[k]=d
    if "matrix8" not in rows:raise ValueError("matrix8 comparison absent")
    rng=np.random.default_rng(184400);results={}
    base=rows["matrix8"]
    for k,d in rows.items():
        if k=="matrix8":continue
        out=[]
        for i,condition in enumerate(base[0]["dev"]):
            dif=[]
            for a,b in zip(base,d):
                xa=a["dev"][i];xb=b["dev"][i]
                assert xa["config"]==xb["config"] and xa["world_ids"]==xb["world_ids"] and xa["digest"]==xb["digest"],"nonpaired dev"
                dif.append(np.asarray(xa["primary"]["world_accuracy"])-np.asarray(xb["primary"]["world_accuracy"]))
            v=np.stack(dif)
            rb=[v[rng.integers(3,size=3)][:,rng.integers(v.shape[1],size=v.shape[1])].mean() for _ in range(2000)]
            out.append({"condition":condition["config"],"matrix8_minus_other":float(v.mean()),"seed_deltas":v.mean(1).tolist(),"bootstrap95":np.quantile(rb,[.025,.975]).tolist()})
        results[k]=out
    (P/"equal_state_dev_pair.json").write_text(json.dumps(results,indent=2))
    print("development comparators:",", ".join(rows))
if __name__=="__main__":main()
