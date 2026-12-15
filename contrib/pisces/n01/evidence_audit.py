"""Replay synthetic research trials without an actuator, and intervene on neural credit.

Input is a fresh Headlong experiment, not an import of user histories.
Compare the revised state with one built without credit from the beginning
and with the same uninterrupted sensory sequence using unconditional credit.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import torch

from . import world_fit
from .__main__ import Session
from .basis import Atom
from .cooperation import require
from .joint_trace import encode,seal
from .world_loop import Condition


def pairs(home):
    path, = (home/"trajectories").glob("*-pisces-n01/trajectory.jsonl")
    if path.is_symlink() or path.stat().st_size>32*1024*1024:
        raise ValueError("invalid synthetic input")
    prior = "0"*64
    with path.open("rb") as f:
        header = json.loads(f.readline())
        require(header["type"]=="trajectory","unknown trajectory")
        request = None
        for i,line in enumerate(f):
            raw = json.loads(line)
            require(i<256 and raw["part"]==i+1 and raw["previous"]==prior and
                    raw["source"]=="pisces-n01" and
                    raw["type"]==("pisces-n01-input" if i%2==0 else "pisces-n01-output"),
                    "unexpected link")
            prior = seal(raw)
            payload = json.loads(raw["content"])
            if request is None:
                request = payload
            else:
                yield request,payload,prior
                request = None
        require(request is None,"incomplete request")


def audit(home,weights,report):
    net,meta = world_fit.load(weights)
    model = meta["digest"]
    actual,clean,old = [Session(net,model) for _ in range(3)]
    blocked = asdict(Condition(Atom("not-assigned",("comparison",)),1))
    measured = json.loads(report.read_bytes())
    require(measured["end"]["revision"]==model,"different actor")
    offers = {}
    rows = []
    count = clicked = preparations = 0
    changed = None
    before = None
    seen = []
    for step,out,chain in pairs(home):
        response = actual(step)
        count += 1
        require(encode(response)==encode(out),"replay differs at "+str(count))
        if step[0]=="begin":
            clean(step)
            old(step)
        elif step[0]=="predict":
            offers[out["ticket"]] = step
        elif step[0]=="release":
            _,ticket,which = step
            plan = offers.pop(ticket)
            withhold = len(plan)>4 and bool(plan[4])
            for shadow in (clean,old):
                mask = [blocked] if withhold and shadow is clean else []
                current = shadow(["predict",*plan[1:3],[],mask])
                sent = shadow(["release",current["ticket"],which])
                require(sent["motor"]==out["motor"],"different physical input")
            clicked += int(out["motor"][4])
        elif step[0]=="receipt":
            for shadow in (clean,old):
                shadow(["receipt",shadow.status()["ticket"],*step[2:]])
            before = actual.status()
        elif step[:2]==["study","prepare"]:
            preparations += 1
            seen.append(sha256(out["text"].encode()).hexdigest())
        elif step[:2]==["study","result"]:
            if changed is None and out["rebuilt"]>0:
                changed = dict(matches_preceding=before["state"]==old.status()["state"],
                               matches_reconstruction=out["state"]==clean.status()["state"],
                               diverges_from_uncorrected=out["state"]!=old.status()["state"])
            rows.append(step[3])
    require(encode(actual.status())==encode(measured["end"]),"different final state")
    require(seen==[r["prompt"] for r in measured["suggestions"]],"different language input")
    require(len(rows)==len(set(rows))==clicked,"one practical receipt per real click")
    require(changed and all(changed.values()),"could not reproduce the credit intervention")
    return dict(actor=model,pairs=count,prefix=chain,clicks=clicked,reissued=0,proposals=preparations,
                observations=actual.status()["received"],at_revision=changed,
                ending_matches_reconstruction=actual.status()["state"]==clean.status()["state"],
                ending_matches_uncorrected=actual.status()["state"]==old.status()["state"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("home","weights","summary"):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(audit(args.home,args.weights,args.summary),indent=2))
