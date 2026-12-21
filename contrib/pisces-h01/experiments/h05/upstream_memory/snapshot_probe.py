#!/usr/bin/env python3
"""Distinct-process snapshot round trip / read-set audit for research cells.
Python audit restrictions are defense in depth, not an OS-isolated security boundary.
Neither child reads historical input files; no history is ever saved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import socket
import numpy as np
import torch
from probe_cells import Probe, make_history, make_query, store_bytes, H, D_INPUT, digest

def load_weights(args):
    torch.manual_seed(args.seed)
    model=Probe(args.family,"full")
    # Fully materialized weight shape, strict matching, no executable pickle.
    state0=model.state_dict()
    with np.load(args.weights,allow_pickle=False) as z:
        if set(z.files)!=set(state0): raise RuntimeError("keys mismatch")
        payload={}
        for k, v in state0.items():
            item=z[k]
            if item.shape!=tuple(v.shape) or item.dtype!=v.cpu().numpy().dtype:
                raise RuntimeError(f"schema mismatch {k}")
            if not np.isfinite(item).all(): raise RuntimeError("nonfinite")
            payload[k]=torch.from_numpy(item.copy())
    model.load_state_dict(payload,strict=True)
    model.eval()
    return model

def state_from_npz(model, p):
    with np.load(p,allow_pickle=False) as z:
        init=model.initialize(1)
        keys=list(z.files)
        if keys!=[str(i) for i in range(len(init))]: raise RuntimeError("state schema keys")
        result=[]
        for k, template in zip(keys,init):
            a=z[k]
            if a.dtype!=template.detach().cpu().numpy().dtype or a.shape!=tuple(template.shape) or not np.isfinite(a).all():
                raise RuntimeError("state dtype/shape/value")
            result.append(torch.from_numpy(a.copy()))
        return tuple(result)

def seal(allowed):
    allowed={str(p.resolve()) for p in allowed}
    seen=[]
    def hook(event,args):
        if event.startswith("socket.") or event.startswith("subprocess.") or event in ("os.system","os.exec"):
            seen.append({"event":event,"denied":True})
            raise PermissionError(f"sealed {event}")
        if event=="open":
            path=args[0]
            if isinstance(path,int): return
            path=os.path.realpath(os.fsdecode(path))
            permitted=path in allowed
            seen.append({"event":event,"path":path,"allowed":permitted})
            if not permitted: raise PermissionError(f"sealed read set {path}")
    sys.addaudithook(hook)
    return seen

@torch.inference_mode()
def main(args):
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    m=load_weights(args)
    # warm numerical kernels before seal; no history/model/API involved.
    m.readout(m.initialize(1),torch.zeros(1,D_INPUT))
    bundle=args.bundle
    bundle.mkdir(parents=True,exist_ok=True)
    statef=bundle/"state.npz"; queryf=bundle/"query.npz"
    manifest=bundle/"manifest.json"
    if args.mode=="encode":
        rng=np.random.default_rng(8191)
        hist,oracle=make_history(rng,1,8,True)
        s=m.encode(hist)
        q,g,_=make_query(rng,oracle)
        scores,_=m.readout(s,q)
        np.savez_compressed(statef,**{str(i):x for i,x in enumerate(m.checkpoint(s))})
        np.savez_compressed(queryf,query=q.numpy())
        info={"schema":"h05-cell-state-v1","scope":"synthetic-fixture","family":args.family,
            "weight_hash":digest(args.weights),"state_hash":digest(statef),"query_hash":digest(queryf),
            "state_bytes":store_bytes(s),"watermark":len(hist),"query_after_encoding":True}
        manifest.write_text(json.dumps(info,indent=2))
        np.savez_compressed(args.result, scores=scores.numpy(), gold=g.numpy())
        return
    # Only weight/scope/schema hashes + bounded numeric state and current query.
    info=json.loads(manifest.read_text())
    if info["schema"]!="h05-cell-state-v1" or info["scope"]!="synthetic-fixture" or info["family"]!=args.family or info["weight_hash"]!=digest(args.weights):
        raise RuntimeError("snapshot identity mismatch")
    if info["state_hash"]!=digest(statef) or info["query_hash"]!=digest(queryf): raise RuntimeError("bundle integrity")
    # Audit starts before actual state/current query reads, after code/model imports.
    seen=seal([statef,queryf,args.result])
    s=state_from_npz(m,statef)
    if store_bytes(s)!=info["state_bytes"]: raise RuntimeError("capacity mismatch")
    with np.load(queryf,allow_pickle=False) as z: q=torch.from_numpy(z["query"].copy())
    if q.shape!=(1,D_INPUT) or q.dtype!=torch.float32 or not torch.isfinite(q).all(): raise RuntimeError("query invalid")
    # Demonstrate audit denial on an existing synthetic evaluator file and socket constructor.
    canary=False; network=False
    try:
        with open(bundle/"denied_history_canary.txt","rb") as f: f.read()
    except PermissionError: canary=True
    try: socket.socket()
    except PermissionError: network=True
    scores,_=m.readout(s,q)
    # json only; do not load reference logits in reader.
    out={"scores":scores.tolist(),"audit_readset":seen,"history_canary_denied":canary,
         "socket_constructor_denied":network,"state_bytes":store_bytes(s),
         "preseal_reads":["upstream local source modules","numeric model weights","manifest.json","state and query bytes for integrity hash"],
         "strict_os_isolation":"NOT_RUN; Python audit hook only; no subprocess/remote API attempted"}
    args.result.write_text(json.dumps(out,indent=2))
if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("mode",choices=["encode","read"])
    a.add_argument("--family",choices=["cmm","plastic"],required=True)
    a.add_argument("--seed",type=int,required=True)
    a.add_argument("--weights",type=Path,required=True)
    a.add_argument("--bundle",type=Path,required=True)
    a.add_argument("--result",type=Path,required=True)
    main(a.parse_args())
