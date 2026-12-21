"""NumPy-only independent development sample audit of the G3 task contract."""
import json,hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from p01_schema import decode_query,decode_event
from p01_data import sample_history,sample_queries,ACTION_TRAIN,ACTION_TEST,RULE_TRAIN,RULE_TEST
from collections import Counter

TRAIN=("F01","F02","F03","F04","F05","F06","D01","D02","D03","F07")
DEV=("F05_COMB","F05_DEPTH","D02_RULE","D03_COMB","TRANSFER")

def main():
    ops=Counter();hops=Counter();actions=Counter();train_pairs=set()
    dev=Counter();errors=[]
    # No confirmation IDs or final seed material. Train/dev only static checks.
    for family in TRAIN:
        for seed in range(128):
            h,t=sample_history("train",700000+seed,family,entities=4)
            qs=sample_queries(h,t,800000+seed,n=4)
            for row in qs.features:
                d=decode_query(row)
                ops[d["op"]]+=1
                if d["hops"] is not None:
                    hops[d["hops"]]+=1
                for a in d["actions"]:
                    actions[a]+=1
                for a,b in zip(d["actions"],d["actions"][1:]):
                    train_pairs.add((a,b))
    if set(ops)!={"VALUE","FOLLOW","PREDICT","RULE"}:
        errors.append("missing train query op")
    if set(hops)!={1,2,3}:
        errors.append("unexpected hop training support")
    if train_pairs-set(ACTION_TRAIN):
        errors.append("heldout ordered adjacent pair appears in train")
    if train_pairs!=set(ACTION_TRAIN):
        errors.append("not all train action pairs sampled")
    for family in DEV:
        for seed in range(128):
            h,t=sample_history("dev",1700000+seed,family,entities=4)
            qs=sample_queries(h,t,1800000+seed,n=4)
            if family=="D02_RULE":
                rr=tuple(t.rules[a] for a in range(4))
                if rr not in RULE_TEST or rr in RULE_TRAIN:
                    errors.append("rule permutation leakage")
            for row,meta in zip(qs.features,qs.strata):
                d=decode_query(row)
                dev[(family,"n")]+=1
                if family in ("F05_COMB","TRANSFER"):
                    # Train maps each relation as single full n-cycle. Novel map
                    # has at least one self-loop; inspect queried relation only.
                    edges=[decode_event(e) for e in h.events]
                    loops=[e for e in edges if e["op"]=="LINK" and e["relation"]==d["relation"]
                           and e["entity"]==e["object"]]
                    if not loops:
                        errors.append("heldout topology not distinct")
                    if meta["distinguishing"]:dev[(family,"distinguishing")]+=1
                if family=="F05_DEPTH" and not 4<=d["hops"]<=6:
                    errors.append("depth not OOD")
                if family=="D03_COMB":
                    if tuple(d["actions"]) not in ACTION_TEST or tuple(d["actions"]) in train_pairs:
                        errors.append("action pair leakage")
                if family=="TRANSFER":
                    if d["op"]!="FOLLOW" or not d["actions"]:
                        errors.append("transfer lacks composed public operations")
    # Explicitly preserve failed checks, rather than omit surprising data.
    out={"scope":"NumPy development sample, not independent confirmation", "sample_worlds_each_family":128,
         "train_query_operations":dict(ops),"train_hops":dict(hops),"train_action_tokens":dict(actions),
         "train_adjacent_pairs":[list(x) for x in sorted(train_pairs)],
         "dev_query_counts":{"::".join(k):v for k,v in dev.items()},
         "source_sha256":{x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest()
                          for x in ("p01_schema.py","p01_data.py")},
         "errors":errors,"status":"PASS" if not errors else "FAIL"}
    path=ROOT/"deliberation"/"data_contract_audit.json"
    path.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))
    if errors: raise SystemExit(1)
if __name__=="__main__":main()
