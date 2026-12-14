"""Score the cold calendar test after all model processes have exited."""
import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from . import event_score,seal
from .backbone import file_id
from .event_score import Outcome,score


def unshuffle(responses,seed,n):
    order,columns = seal.orders(seed,n)
    rows = torch.arange(2*n)[:,None]
    idx = torch.tensor(columns).argsort(1)
    inverse = torch.tensor(order).argsort()
    if not all(t.shape[:2]==(2*n,6) for t in responses.values()):
        raise ValueError("incomplete trial")
    return {k:t[rows,idx][inverse] for k,t in responses.items()}


def replace_pairs(x):
    return x.unflatten(0,(-1,2)).flip(1).flatten(0,1)


def arm(data,name,swap=False):
    # Their questions are identical. The two full inferences have already
    # been performed independently. Score both against the twin world.
    def fetch(kind,key):
        x = data[kind+"."+key]
        return replace_pairs(x) if swap else x
    native = name in ("native","clear","cut_read","no_feedback")
    raw_name = "native" if name=="no_feedback" else name
    behavior = "base" if name=="no_feedback" else name
    pointer = ("zero" if name=="clear" else "base") if native else name
    primary = Outcome(fetch(raw_name,"choice"),fetch(behavior,"pages"),
                      fetch(behavior,"action"),fetch(pointer,"source"))
    extra = tuple(fetch(raw_name,k) for k in ("token","confidence","mass")) if native else None
    return primary,extra


def confirm_outputs(data,tokens):
    ids = torch.tensor(tokens)
    if ids.shape!=(8,) or len(set(tokens))!=8:
        raise ValueError("invalid word inventory")
    for tag in ("native","clear","cut_read"):
        matches = data[tag+".actual_id"][:,:,None]==ids
        codes = torch.where(matches.any(-1),matches.long().argmax(-1),-1)
        if not torch.equal(codes,data[tag+".token"]):
            raise ValueError("raw token code mismatch")
        mid = (data[tag+".mass"]*matches).sum(-1)
        if not torch.allclose(mid[matches.any(-1)],data[tag+".confidence"][matches.any(-1)]):
            raise ValueError("best word probability mismatch")


def assess(design,values,with_language):
    scores = {}
    trials = ("base","no_time","no_similarity","zero")
    if with_language:
        trials += ("native","no_feedback","cut_read","clear")
    for name in trials:
        result,extra = arm(values,name)
        scores[name] = score(design,result,native=extra)
        if name in ("native","base"):
            if name=="native":
                secondary = score(design,result)
                scores["forced_with_native_actions"] = secondary
            swapped,extra = arm(values,name,True)
            scores[name+"_twin_world"] = score(design,swapped,native=extra)
    return scores


def paired_changes(a,b,seed=91997):
    """Paired bootstrap at the generated background level. Names may recur."""
    pairs = np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    if pairs.ndim!=1 or len(pairs)<2 or not np.isin(pairs,[-1.,0.,1.]).all():
        raise ValueError("expect binary paired data")
    rng = np.random.default_rng(seed)
    deltas = rng.choice(pairs,size=(10000,len(pairs))).mean(1)
    return dict(n=len(pairs),mean=float(pairs.mean()),better=int((pairs>0).sum()),
                worse=int((pairs<0).sum()),interval=np.quantile(deltas,[.025,.975]).tolist(),
                seed=seed,draws=len(deltas),unit="background. people and group names recur.")


def run(args):
    ledger,writer,reader = [json.loads(path.read_text()) for path in (args.protocol,args.writer,args.reader)]
    if (ledger["generator"]!=file_id(seal.__file__)
            or ledger["experiment"]!=file_id(Path(__file__).with_name("encounters.py"))
            or ledger["design"]!=file_id(Path(__file__).with_name("event_data.py"))
            or ledger["digests"]["arrivals"]!=writer["arrivals"]
            or ledger["digests"]["later"]!=reader["questions"] or writer["memory"]!=reader["memory"]
            or writer["basis"]!=reader["basis"] or reader["outputs"]!=file_id(args.outputs)
            or writer["base"]["revision"]!=reader["base"]["revision"]
            or reader["requests"]!=12*ledger["pairs"]):
        raise ValueError("wrong handoff, feature basis or experiment")
    seed,n = ledger["seed"],ledger["pairs"]
    design,_,_ = seal.materialize(ledger["suite"],seed,n)
    data = unshuffle(load_file(str(args.outputs)),seed,n)
    if "tokens" in reader:
        confirm_outputs(data,reader["tokens"])
    result = assess(design,data,"tokens" in reader)
    deltas = {}
    for primary,reference in (("base","zero"),("base","no_time"),("native","base"),
                              ("native","cut_read"),("native","no_feedback"),("native","clear")):
        if primary in result and n>1:
            deltas[primary+" minus "+reference] = paired_changes(result[primary]["pair_joint"],
                                                                 result[reference]["pair_joint"])
    return dict(protocol=ledger,encoder=writer,responder=reader,scores=result,paired=deltas,
                source=file_id(__file__),scorer=file_id(event_score.__file__),
                swap="Independent forward passes with identical questions. Rescored against the twin.",
                flag="Page predictions must cover seven pages. Abstaining opens none.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for field in ("protocol","writer","reader","outputs"):
        cli.add_argument(field,type=Path)
    print(json.dumps(run(cli.parse_args()),indent=2,allow_nan=False))
