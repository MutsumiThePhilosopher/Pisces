"""Composite role/context fresh blind gate: same D01/G12 plus mixed record retention."""
import argparse,hashlib,gzip,json,sys,time,resource,collections
from pathlib import Path
import numpy as np
import torch
from confirm import *
from confirm_equal_state import evaluate
from models.deliberation_context import load_core
from summarize_g12 import ci
class ContextAdapter(TorchAdapter):
    def out(self,s,q,ticks=0,intervention="none",idle=0,elapsed=0):
        return super().out(s,q,ticks,intervention,idle,elapsed)
def adapter(path):
    a=ContextAdapter.__new__(ContextAdapter);a.t=torch;a.m=load_core(path).eval();a.kind="deliberation"
    return a
def encode_mode(a,x,mode):
    with torch.no_grad():
        s=a.m.initialize(batch=len(x))
        for e in x.transpose(1,0,2):s=a.m.foundation.observe(s,e,context_override=mode)
    return s
def d01(models,secret):
    ws=[(*sample_history("confirm",world_seed(secret,"COMPOSITE-D01",i),"D01",4),world_seed(secret,"COMPOSITE-D01",i,"query")) for i in range(512)]
    rows={name:[] for name in models}
    for start in range(0,512,32):
        chunk=ws[start:start+32];x=np.stack([h.events for h,t,qs in chunk])
        assert np.all(np.any(x!=0,-1))
        # All numerical states generated before future question. Swaps are fixed
        # cyclic donor permutations within batch, never selected by answers.
        states={name:{k:encode_mode(a,x,k) for k in (None,"zero","x_control","swap")} for name,a in models.items()}
        qs=[sample_queries(h,t,seed,n=4) for h,t,seed in chunk]
        q=np.stack([v.features for v in qs]);gold=np.stack([v.labels for v in qs])
        common=[]
        for j,(h,t,seed) in enumerate(chunk):
            d=[decode_event(e) for e in h.events]
            first=next(i for i,e in enumerate(d) if e["op"]=="TRANSITION")
            old=[int(oracle(h.events[:first],v,h.nvalues)) for v in q[j]]
            gold2=[int(oracle(h.events,v,h.nvalues)) for v in q[j]];assert gold2==gold[j].tolist()
            actedset={e["entity"] for e in d if e["op"]=="TRANSITION"}
            acted=[decode_query(v)["entity"] in actedset for v in q[j]]
            changed=[a!=b for a,b in zip(old,gold2)];assert all(not c or a for c,a in zip(changed,acted))
            common.append({"world":h.world,"gold":gold2,"old_gold":old,"acted":acted,"changed":changed,
                           "B0":1/h.nvalues,"B1_last":[B1(h.events,v,h.nvalues) for v in q[j]],"B2":gold2})
        for name,a in models.items():
            logits={"intact" if k is None else k:a.out(s,q,ticks=0,elapsed=0) for k,s in states[name].items()}
            for j,w in enumerate(common):rows[name].append({**w,"logits":{k:np.asarray(v[j],np.float32).tolist() for k,v in logits.items()}})
    return rows
def mixed(models,secret):
    tasks=(("value_after_links","F05"),("value_after_rules","D02"),("rules_after_transitions","D02"))
    for task,family in tasks:
        ws=[sample_history("confirm",world_seed(secret,"MIXED-"+task,i),family,4)[0] for i in range(512)]
        buckets=collections.defaultdict(list)
        for i,h in enumerate(ws):
            ops=[decode_event(e)["op"] for e in h.events]
            initial=next(j for j,z in enumerate(ops) if z!="SET")
            if task=="value_after_links":b,a=h.events[:initial],h.events
            elif task=="value_after_rules":
                end=next(j for j,z in enumerate(ops) if z=="TRANSITION");b,a=h.events[:initial],h.events[:end]
            else:
                end=next(j for j,z in enumerate(ops) if z=="TRANSITION");b,a=h.events[:end],h.events
            buckets[len(b),len(a)].append((i,h,b,a))
        rows={k:[] for k in models}
        for seq in buckets.values():
            for start in range(0,len(seq),32):
                chunk=seq[start:start+32];xb=np.stack([b for i,h,b,a in chunk]);xa=np.stack([a for i,h,b,a in chunk])
                # Encode all before/after states for every frozen candidate first.
                ss={k:(m.encode(xb),m.encode(xa)) for k,m in models.items()}
                qq=[];common=[]
                for i,h,b,a in chunk:
                    q=np.stack([query("VALUE",int(e)) for e in h.entities] if task.startswith("value") else [query("RULE",actions=(j,)) for j in range(4)])
                    yb=[int(oracle(b,v,h.nvalues)) for v in q];ya=[int(oracle(a,v,h.nvalues)) for v in q];assert yb==ya
                    qq.append(q);common.append({"world":h.world,"gold":yb,"before_events":len(b),"after_events":len(a),"query_sha256":hashlib.sha256(q.tobytes()).hexdigest()})
                q=np.stack(qq)
                for name,m in models.items():
                    sb,sa=ss[name];lb=m.out(sb,q);la=m.out(sa,q)
                    for j,w in enumerate(common):
                        rows[name].append({**w,"logits":{"before":lb[j].tolist(),"after":la[j].tolist()}})
        order={h.world:i for i,h in enumerate(ws)}
        for name,rr in rows.items():
            rr.sort(key=lambda w:order[w["world"]]);yield name,{"condition":task,"raw":rr,"n":512}

def main():
    p=argparse.ArgumentParser();p.add_argument("--registry",required=True);p.add_argument("--registry-sha",required=True);p.add_argument("--seed",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    secret=sys.stdin.read().strip() if a.seed=="-" else a.seed
    commit=hashlib.sha256(secret.encode()).hexdigest();assert commit==(ROOT/"prereg/blind_seed_composite_d01.sha256").read_text().strip()
    assert hashfile(a.registry)==a.registry_sha
    reg=json.load(open(a.registry));out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    models={};meta={}
    # Registry entry format normalized from original freeze and hash checked.
    entries=[{"mode":mode,**candidate} for mode,spec in reg["variants"].items() for candidate in spec["candidates"]]
    for e in entries:
        k=f'{e["mode"]}-s{e["seed"]}';p=ROOT/e["path"];assert hashfile(p)==e["sha256"];assert k not in models
        for fn,h in e["source_sha256"].items():assert hashfile(ROOT/fn)==h
        models[k]=adapter(p);meta[k]={"candidate":str(p),"sha256":e["sha256"],"kind":"context-deliberation","k":0,"seed_commitment":commit,"registry_sha256":a.registry_sha}
        with gzip.open(out/f"{k}.jsonl.gz","xt",compresslevel=1) as f:f.write(json.dumps({"meta":meta[k]})+"\n")
    assert set(models)=={f"{v}-s{s}" for v in ("state","x_control") for s in (11,23,47)}
    for name,rows in d01(models,secret).items():
        with gzip.open(out/f"{name}.jsonl.gz","at",compresslevel=1) as f:f.write(json.dumps({"condition":"D01","raw":rows},separators=(",",":"))+"\n")
        print(name,"D01",np.mean([np.mean(np.argmax(w["logits"]["intact"],-1)==w["gold"]) for w in rows]),flush=True)
    for name,row in mixed(models,secret):
        with gzip.open(out/f"{name}.jsonl.gz","at",compresslevel=1) as f:f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
        print(name,row["condition"],np.mean([np.mean(np.argmax(w["logits"]["after"],-1)==w["gold"]) for w in row["raw"]]),flush=True)
    for c in CONDITIONS:
        if not c[0].startswith(("F01","F02","F03","F04")):continue
        for name,row in evaluate(models,secret,c,512):
            with gzip.open(out/f"{name}.jsonl.gz","at",compresslevel=1) as f:f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
            print(name,c[0],row["summary"]["base"]["accuracy"],flush=True)
if __name__=="__main__":main()
