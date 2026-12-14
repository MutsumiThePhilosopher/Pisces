"""Generate and grade the independent raw-text and retrieval controls.

Only the intervened question is used so each background contributes one
paired language trial regardless of how many other questions could be asked.
"""
import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
from safetensors.torch import load_file
import torch

from .backbone import file_id
from .event_score import frequency
from . import seal


def project(ledger):
    if ledger["generator"]!=file_id(seal.__file__):
        raise ValueError("wrong split generator")
    n,seed = ledger["pairs"],ledger["seed"]
    cases,_,_ = seal.materialize(ledger["suite"],seed,n)
    rows,known,source,roles = [],[],[],[]
    for i in range(0,len(cases),2):
        a,questions = cases[i]
        b,other = cases[i+1]
        diff = [q for q in questions if a.evidence(q)[1].day!=b.evidence(q)[1].day]
        if questions!=other or len(diff)!=1:
            raise ValueError("not a single-question intervention")
        request = diff[0]
        roles.append(request.role)
        for h in a,b:
            rows.append([h.observed(),request.text])
            index,event = h.evidence(request)
            known.append(event.day)
            source.append(index)
    order = list(range(len(rows)))
    Random(seed^0x1DB3).shuffle(order)
    return [rows[k] for k in order],np.argsort(order),np.array(known),np.array(source),np.array(roles)


def write(ledger,output):
    data,*_ = project(ledger)
    with output.open("x") as f:
        json.dump(data,f,ensure_ascii=False)
    return dict(suite=ledger["suite"],pairs=ledger["pairs"],rows=file_id(output))


def grade(ledger,rows,manifest,answers):
    data,inverse,truth,source,roles = project(ledger)
    if (manifest["responses"]!=file_id(answers) or manifest["rows"]!=file_id(rows)
            or json.loads(rows.read_text())!=json.loads(json.dumps(data))):
        raise ValueError("different trial")
    values = load_file(str(answers))
    ids = torch.tensor(manifest["tokens"])
    result = {}
    for name in manifest["modes"]:
        def get(key):
            x = values[name+"."+key]
            if len(x)!=len(truth) or not torch.isfinite(x).all():
                raise ValueError("incomplete output")
            return x.numpy()[inverse]
        raw = get("token")
        forced = get("choice").argmax(1)
        selected = get("actual_id")
        if not np.array_equal(raw==truth,selected==ids.numpy()[truth]):
            raise ValueError("misreported first token")
        ok = raw==truth
        both = ok.reshape(-1,2).all(1)
        kept = (get("mask")&(1<<source))!=0
        confidence = get("confidence")
        result[name] = dict(raw=frequency(ok),paired=frequency(both),pair_ok=both.astype(int).tolist(),
                            forced=frequency(forced==truth),forced_paired=frequency((forced==truth).reshape(-1,2).all(1)),
                            retained=frequency(kept),outside=frequency(raw<0),
                            wrong_over_90=frequency((~ok)&(confidence>.9)),
                            by_question=[frequency(both[roles==i]) for i in range(3)])
    return dict(protocol=ledger,source=file_id(__file__),reader=manifest,summary=result,
                note="Only the changed question. Speech, not the joint score. No simulated action.")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("ledger",type=Path)
    cli.add_argument("rows",type=Path)
    cli.add_argument("--reader",type=Path)
    cli.add_argument("--responses",type=Path)
    args = cli.parse_args()
    ledger = json.loads(args.ledger.read_text())
    if bool(args.reader)!=bool(args.responses):
        cli.error("provide reader and responses together")
    result = (grade(ledger,args.rows,json.loads(args.reader.read_text()),args.responses)
              if args.reader else write(ledger,args.rows))
    print(json.dumps(result,indent=2,allow_nan=False))
