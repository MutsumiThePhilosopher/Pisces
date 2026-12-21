"""Three-seed paired comparisons on identical world IDs; all raw gzip JSONL retained."""
import json,gzip,sys,argparse
from pathlib import Path
import numpy as np
from summarize_g12 import ci,conv
def read(p):
    with gzip.open(p,"rt") as f:
        m=json.loads(next(f))["meta"];rows={r["condition"]:r for l in f if (r:=json.loads(l))}
    return m,rows
def main():
    p=argparse.ArgumentParser();p.add_argument("--directory",required=True);p.add_argument("--out",required=True);p.add_argument("--reference-directory",required=True);a=p.parse_args()
    root=Path(a.directory);groups={}
    for path in sorted(root.glob("*.jsonl.gz"))+sorted(Path(a.reference_directory).glob("matrix8-*.jsonl.gz")):
        arch,seed=path.name.removesuffix(".jsonl.gz").rsplit("-s",1);groups.setdefault(arch,{})[int(seed)]=read(path)
    assert all(set(g)=={11,23,47} for g in groups.values())
    reference=groups["matrix8"][11][1];out={"groups":{},"comparisons":{}}
    for arch,seeds in groups.items():
        out["groups"][arch]={"hashes":[seeds[s][0]["sha256"] for s in sorted(seeds)],"conditions":{}}
        for c,ref in reference.items():
            data=[seeds[s][1][c] for s in (11,23,47)]
            for d in data:
                assert [x["world"] for x in d["raw"]]==[x["world"] for x in ref["raw"]]
                assert [x["gold"] for x in d["raw"]]==[x["gold"] for x in ref["raw"]]
            acc=np.array([[conv(r) for r in d["raw"]] for d in data]);pooled=acc.mean(0)
            sm=[d["summary"]["base"] for d in data]
            out["groups"][arch]["conditions"][c]={"state_bytes":[d["state_bytes"] for d in data],"accuracy_per_seed":acc.mean(1).tolist(),"accuracy_mean":float(pooled.mean()),"world_ci":ci(pooled),"nonlast":[s["nonlast"] for s in sm],"paired":[s["pair_both"] for s in sm],"targeted":[s["target_pair_both"] for s in sm],"zero":[d["summary"]["zero"]["accuracy"] for d in data],"freeze_after1":[d["summary"]["freeze_after1"]["accuracy"] for d in data]}
    for other in groups:
        if other=="matrix8":continue
        out["comparisons"]["matrix8_minus_"+other]={}
        for c in reference:
            d=[]
            for s in (11,23,47):
                x=groups["matrix8"][s][1][c]["raw"];y=groups[other][s][1][c]["raw"]
                d.append([conv(u)-conv(v) for u,v in zip(x,y)])
            d=np.array(d);m=d.mean(0);out["comparisons"]["matrix8_minus_"+other][c]={"delta_each_seed":d.mean(1).tolist(),"delta_mean":float(m.mean()),"world_paired_ci":ci(m)}
    for arch,seeds in groups.items():
        d=[]
        for s in (11,23,47):
            x=seeds[s][1]["F04_0"]["raw"];y=seeds[s][1]["F04_32"]["raw"]
            assert [z["world"] for z in x]==[z["world"] for z in y];assert [z["gold"] for z in x]==[z["gold"] for z in y]
            d.append([conv(v)-conv(u) for u,v in zip(x,y)])
        d=np.array(d);m=d.mean(0);out["groups"][arch]["interference_32_minus_0"]={"delta_each_seed":d.mean(1).tolist(),"delta_mean":float(m.mean()),"world_ci":ci(m)}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print(json.dumps({k:{c:round(100*v["accuracy_mean"],3) for c,v in g["conditions"].items()} for k,g in out["groups"].items()},indent=2))
if __name__=="__main__":main()
