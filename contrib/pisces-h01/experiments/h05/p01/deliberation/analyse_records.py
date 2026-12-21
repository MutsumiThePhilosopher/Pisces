"""Read-only evaluator diagnostics for mixed dense matrix record interference.

No output of this module enters model training/inference. Actual graph paths are
derived solely from visible records AFTER history encoding and are used only to
score address alignments; exact answers never feed the learned query.
"""
from __future__ import annotations
import argparse,hashlib,json,sys
from collections import defaultdict,Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from models.core import load_core,encode_history
from models.deliberation import load_deliberation
from models.deliberation_role import load_core as load_role
from p01_data import sample_history,sample_queries
from p01_schema import decode_event,decode_query,query

def summary(values):
    x=np.asarray(values,dtype=float)
    return {"n":int(x.size),"mean":float(x.mean()) if x.size else None,
            "median":float(np.median(x)) if x.size else None,
            "p90":float(np.quantile(x,.9)) if x.size else None}

def run(model,mode,n=32,k=8):
    foundation=model if mode=="core" else model.foundation
    if foundation.kind!="matrix":raise ValueError("matrix diagnostics only")
    distributions=defaultdict(list);path_counts=defaultdict(Counter);entries=[]
    with torch.no_grad():
        for family in ("F05","D03"):
            for seed in range(31_000_000,31_000_000+n):
                h,t=sample_history("dev",seed,family,entities=4)
                events=torch.from_numpy(h.events.copy())
                s=encode_history(foundation,events.unsqueeze(0))
                # Question comes only after history has been encoded.
                dq=sample_queries(h,t,seed+10_000_000,n=4)
                docs=[decode_event(x) for x in h.events]
                keys=foundation._key(events).numpy()
                for i,a in enumerate(docs):
                    for j,b in enumerate(docs[:i]):
                        aa,bb=a["op"],b["op"]
                        if {aa,bb}=={"SET","LINK"}:
                            name="same_entity_attr_link" if a["entity"]==b["entity"] else "other_entity_attr_link"
                        elif aa==bb=="LINK":
                            name="same_entity_diff_relation" if a["entity"]==b["entity"] and a["relation"]!=b["relation"] else "other_entity_links"
                        elif aa==bb=="RULE_OBS":
                            name="rule_rule"
                        elif {aa,bb}=={"SET","RULE_OBS"}:
                            name="attr_rule"
                        else:continue
                        distributions[name].append(abs(float(keys[i]@keys[j])))
                # Direct VALUE addresses on complete histories, evaluator-only query.
                for entity in h.entities:
                    q=torch.tensor(query("VALUE",int(entity)))[None]
                    akey=foundation._query_key(q).numpy()[0]
                    sims=np.abs(keys@akey)
                    target=[j for j,e in enumerate(docs) if e["op"]=="SET" and e["entity"]==entity][-1]
                    distributions[f"{family}_value_q_attr_cos"].append(float(sims[target]))
                    nearest=int(np.argmax(sims))
                    path_counts[f"{family}_VALUE_direct"]["n"]+=1
                    path_counts[f"{family}_VALUE_direct"]["top1_original_attr"]+=int(nearest==target)
                # Link path indices are evaluator analysis only, never model input.
                for raw,y in zip(dq.features,dq.labels):
                    parsed=decode_query(raw); q=torch.from_numpy(raw.copy())[None]
                    path=[]
                    if parsed["op"]=="FOLLOW":
                        e=parsed["entity"]; rel=parsed["relation"]
                        for _ in range(parsed["hops"]):
                            matches=[j for j,v in enumerate(docs)
                                     if v["op"]=="LINK" and v["entity"]==e and v["relation"]==rel]
                            if not matches:break
                            j=matches[-1];path.append(j);e=docs[j]["object"]
                        path += [j for j,v in enumerate(docs) if v["op"]=="SET" and v["entity"]==e][-1:]
                    addresses=[];logits=[]
                    if mode=="core":
                        addresses.append(foundation._query_key(q).numpy()[0]);logits.append(foundation.readout_tensor(s,q)[0].numpy())
                    else:
                        # Track actual foundation reads, not synthetic re-reads.
                        old=foundation.read_features
                        def readspy(p,current,**kw):
                            addresses.append(foundation._query_key(current).numpy()[0].copy())
                            return old(p,current,**kw)
                        with patch.object(foundation,"read_features",side_effect=readspy):
                            r=model.begin_query(s,q)
                            logits.append(model.readout(r)[0].numpy())
                            for _ in range(k):
                                r=model.think(r,1)
                                logits.append(model.readout(r)[0].numpy())
                    diagnostic=[]
                    for tick,(akey,z) in enumerate(zip(addresses,logits)):
                        sims=np.abs(keys@akey)
                        nearest=int(np.argmax(sims))
                        c=path_counts[f"{family}_k{tick}"]
                        c["n"]+=1;c["correct"]+=int(np.argmax(z)==int(y))
                        if path:
                            c["path_n"]+=1;c["nearest_on_true_path"]+=int(nearest in path)
                            distributions[f"{family}_k{tick}_maxonpath"].append(float(np.max(sims[path])))
                        if tick:
                            distributions[f"{family}_k{tick}_q_cos_change"].append(float(1-addresses[tick-1]@akey))
                        diagnostic.append({"tick":tick,"nearest_record":docs[nearest],
                                           "nearest_record_index":nearest,"abs_cos":float(sims[nearest]),
                                           "path_cos":[float(sims[j]) for j in path],
                                           "prediction":int(np.argmax(z))})
                    entries.append({"world":h.world,"family":family,"question":parsed,
                                    "true_label":int(y),"true_path_indices_evaluator_only":path,
                                    "diagnostic":diagnostic})
    return {"cosine_distributions":{k:summary(v) for k,v in distributions.items()},
            "counts":{k:dict(v) for k,v in path_counts.items()},"entries":entries}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("checkpoint",type=Path);p.add_argument("--mode",choices=("core","delib","role"),required=True)
    p.add_argument("--n",type=int,default=32);p.add_argument("--k",type=int,default=8);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if not 1<=a.n<=512 or not 0<=a.k<=16:raise ValueError("diagnostic parameter")
    torch.set_num_threads(1)
    model=load_core(a.checkpoint) if a.mode=="core" else (load_role(a.checkpoint) if a.mode=="role" else load_deliberation(a.checkpoint))
    r=run(model,a.mode,a.n,a.k)
    out={"scope":"development diagnostic only, evaluator-only path scoring", "weights_sha256":hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
         "mode":a.mode,"n_worlds_per_family":a.n,"k":a.k,**r}
    a.out.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({"cosine_distributions":r["cosine_distributions"],"counts":r["counts"]},indent=2))
