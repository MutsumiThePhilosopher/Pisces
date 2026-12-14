"""Collect independent branches on practice material, never on a live account."""
import argparse
import json
from pathlib import Path
import sys
import time

from safetensors.torch import save_file
import torch

from . import discovery,discovery_tools,discovery_room,investigation,question_bank
from .backbone import file_id,resources
from .discovery_tools import Folder
from .question_bank import actor,variants


def identity(path):
    return dict(actor=file_id(path),sources={
        m.__name__:file_id(m.__file__) for m in
        (discovery,discovery_room,discovery_tools,question_bank,investigation)})


def example(item,probes,predict):
    menu = item.visible
    history = menu.past+menu.recent
    if len(history)!=16 or not 0<=len(probes)<=12 or len(item.future)!=12:
        raise ValueError("unexpected scenario")
    with Folder() as lab:
        old = [item.observation(lab,step,k) for step in ("past","recent")
               for k in range(len(getattr(menu,step)))]
        # A branch observes one individual probe. Outcomes only enter
        # practice losses after its forecast and the earlier state exist.
        receipts = [lab.contains(option,item.live) for option in probes]
        outcomes = [lab.contains(q,item.live) for q in item.future]
        calls = lab.calls
    n = len(probes)
    # Missing slots carry neutral estimates, no receipt loss and no authority.
    all_values = predict(history+probes+item.future)
    before,proposed,after = all_values.split((16,n,12))
    candidates = torch.full((12,7),.5)
    candidates[:n] = proposed
    return dict(history=before,candidates=candidates,later=after,
                received=torch.tensor(old),taken=torch.arange(12)<n,
                answers=torch.tensor(receipts+[False]*(12-n)),labels=torch.tensor(outcomes)),calls


def collect(model,path,number,seed):
    if path.exists() or not 128<=number<=8192:
        raise ValueError("a bounded fresh training file is required")
    start = time.monotonic()
    torch.set_num_threads(1)
    predict = actor(model)
    rows = []
    calls = 0
    for k in range(number):
        item = investigation.face(seed+k,"fit")
        probes = variants(item.visible,seed+k+83571)
        row,cost = example(item,probes,predict)
        calls += cost
        rows.append(row)
        if (k+1)%512==0:
            print(k+1,calls,round(time.monotonic()-start,2),file=sys.stderr,flush=True)
    raw = {key:torch.stack([row[key] for row in rows]) for key in rows[0]}
    if calls!=int(raw["taken"].sum())+number*28:
        raise ValueError("unmatched practice cost")
    details = dict(version=identity(model),collector=file_id(__file__),split="fit",
                   count=number,seed=seed,actual=calls,options=int(raw["taken"].sum()))
    save_file(raw,path,metadata={"protocol":json.dumps(details)})
    return dict(protocol=details,output=file_id(path),elapsed=time.monotonic()-start,resources=resources())


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--count",type=int,default=8192)
    cli.add_argument("--seed",type=int,default=23927511)
    args = cli.parse_args()
    print(json.dumps(collect(args.model,args.output,args.count,args.seed),indent=2,allow_nan=False))
