"""Expand learned dense matrix capacity without a symbolic address table.

Derived research candidate only: never inherits G1/G2 or previous state.
The old trained transforms seed a subspace; fresh trainable dimensions receive
small random initialization. Histories must be freshly encoded with new weights.
"""
import argparse, hashlib,json
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import Core,load_core,EVENT_DIM,QUERY_DIM

def expand(old,new_key=32,new_value=32,epsilon=.01,seed=106):
    if old.kind!="matrix" or not old.key_dim<new_key<=64 or not old.value_dim<new_value<=64:
        raise ValueError("matrix expansion dims")
    if not 0<epsilon<=.1:
        raise ValueError("new dimension initialization")
    torch.manual_seed(seed)
    a,b=old.key_dim,old.value_dim
    new=Core("matrix",hidden=old.hidden,key_dim=new_key,value_dim=new_value,read_hidden=old.read_hidden)
    with torch.no_grad():
        # All keys are learned dense linear maps; old subspace copied, new
        # dimensions random and trainable. No hardcoded entity/role addresses.
        for name,bound in (("entity_key",a),("K",a),("Q",a),("V",b)):
            o,n=getattr(old,name),getattr(new,name)
            n.weight[bound:].mul_(epsilon)
            n.weight[:bound].copy_(o.weight)
            if n.bias is not None:
                n.bias[bound:].mul_(epsilon);n.bias[:bound].copy_(o.bias)
        for name in ("write_gate","forget_gate"):
            o,n=getattr(old,name),getattr(new,name)
            n.weight.zero_()
            n.weight[:,:EVENT_DIM+b].copy_(o.weight)
            n.bias.copy_(o.bias)
        n,o=new.head[0],old.head[0]
        n.weight.zero_()
        n.weight[:,:b].copy_(o.weight[:,:b])
        n.weight[:,new_value:].copy_(o.weight[:,b:])
        n.bias.copy_(o.bias)
        new.head[2].load_state_dict(old.head[2].state_dict(),strict=True)
    return new

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--key",type=int,default=32)
    p.add_argument("--value",type=int,default=32)
    p.add_argument("--seed",type=int,default=106)
    p.add_argument("--epsilon",type=float,default=.01)
    a=p.parse_args(); torch.set_num_threads(1)
    if a.dest.exists(): raise FileExistsError(a.dest)
    old=load_core(a.source)
    new=expand(old,a.key,a.value,a.epsilon,a.seed)
    a.dest.parent.mkdir(parents=True,exist_ok=True)
    new.save(a.dest)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report={"source_sha256":sha(a.source),"derived_sha256":sha(a.dest),
            "old_state_bytes":old.key_dim*old.value_dim*4,
            "new_state_bytes":a.key*a.value*4,"new_key":a.key,"new_value":a.value,
            "epsilon":a.epsilon,"seed":a.seed,"G1":"NOT_RUN","G2":"NOT_RUN",
            "status":"new research candidate; no state identity migration or inherited gate"}
    a.dest.with_suffix(".expansion.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
