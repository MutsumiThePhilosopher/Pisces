#!/usr/bin/env python3
"""Recompute and retain episode-level predictions from saved numeric model weights."""
import json, hashlib
from pathlib import Path
import argparse
import numpy as np
import torch
from run_parity import bits, datasets, make_model, altered_ctm

def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for path in sorted(a.directory.glob("*.json")):
        if path.name.startswith("aggregate"):
            continue
        r=json.loads(path.read_text())
        ck=path.with_suffix(".npz")
        assert hashlib.sha256(ck.read_bytes()).hexdigest()==r["weights_sha256"]
        np.random.seed(r["seed"]);torch.manual_seed(r["seed"])
        model=make_model(r["model"],r["length"],r["ticks"],r["width"])
        train,val,test,ood=datasets(r["length"])
        x,_=bits(train[:r["batch"]],r["length"])
        model(x)
        with np.load(ck,allow_pickle=False) as z:
            model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files},strict=True)
        model.eval()
        arrays={}
        with torch.no_grad():
            for key,ids in (("validation",val),("unseen_sequence_test",test),("extreme_ood",ood)):
                ys=[]; logits=[]; cert=[]; frozen=[]; swapped=[]
                for batch in ids.split(r["batch"]):
                    x,y=bits(batch,r["length"])
                    pr,c,_=model(x)
                    logits.append(pr.reshape(-1,r["length"],2,pr.shape[-1]))
                    if c is not None:
                        cert.append(c)
                    ys.append(y)
                    if r["model"]=="ctm":
                        for kind,out in (("freeze",frozen),("swap",swapped)):
                            vv,_=altered_ctm(model,x,kind)
                            out.append(vv.reshape(-1,r["length"],2,vv.shape[-1]))
                y=torch.cat(ys); l=torch.cat(logits)
                q=l.argmax(2).eq(y[:,:,None]).float().mean((0,1)).tolist()
                assert np.allclose(q,r[key]["accuracy_per_tick"],rtol=0,atol=1e-8), (path,q)
                arrays[key+"_ids"]=ids.numpy()
                arrays[key+"_targets"]=y.numpy().astype(np.int8)
                arrays[key+"_logits"]=l.numpy()
                if cert: arrays[key+"_certainty"]=torch.cat(cert).numpy()
                for tag,ls in (("frozen",frozen),("swapped",swapped)):
                    if ls:
                        z=torch.cat(ls)
                        got=z.argmax(2).eq(y[:,:,None]).float().mean((0,1)).tolist()
                        rkey={"frozen":"intervention_freeze","swapped":"intervention_swap"}[tag]
                        assert np.allclose(got,r[key][rkey]["accuracy_per_tick"],rtol=0,atol=1e-8),(path,tag)
                        arrays[key+"_"+tag+"_logits"]=z.numpy()
        np.savez_compressed(path.with_name(path.stem+"_predictions.npz"),**arrays)
        print(f"verified checkpoint + scores + episode-level arrays: {path.name}",flush=True)
if __name__=="__main__":
    main()
