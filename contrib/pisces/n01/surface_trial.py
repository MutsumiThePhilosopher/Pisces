"""Blinded evaluator for a real two-program transfer. No desktop access or answer file."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from . import optics,world_check,world_fit
from .__main__ import Session,picture
from .joint_trace import encode


class Referee:
    def __init__(self,models):
        self.models = models
        self.live = None
        self.records = []

    @torch.inference_mode()
    def event(self,kind,*values):
        if kind=="begin" and self.live is None:
            self.live = Session(*self.models["actor"])
            self.live(["begin",*values])
            self.row = {"start":self.live.status()["frame"],"history":[]}
            self.evidence = []
            self.simple = 0
            return
        if self.live is None:
            raise ValueError("missing initial frame")
        if kind=="command":
            self.motor, = values
            plan = self.live(["predict",[self.motor],.12])
            self.ticket = plan["ticket"]
            self.live(["release",self.ticket,0])
        elif kind in ("observed","executed"):
            raw,elapsed = values
            self.evidence.append((self.live.last,self.motor))
            prior = self.live.last
            outcome = self.live(["receipt",self.ticket,self.motor,raw,elapsed])
            self.evidence[-1] += (self.live.last,elapsed)
            if kind=="observed":
                self.row["history"].append(sha256(self.live.last.numpy().tobytes()).hexdigest())
                y,w = optics.compare(prior,self.live.last)
                d = world_check.robust_y(y,w).sign().item()
                v = self.motor[3]
                if d and v:
                    self.simple = d*(1 if v>0 else -1)
            else:
                self.row["received"] = outcome["received"]
                self.row["final"] = self.live.status()["frame"]
                self.row["update"] = outcome["revision_nats"]
                self.records.append(self.row)
                self.live = None
                self.evidence.clear()
        elif kind=="options":
            self.options, = values
            self.ticket = self.live(["predict",self.options,.12])["ticket"]
        elif kind=="target":
            raw, = values
            decision = self.live(["goal",self.ticket,raw,None])
            self.row["scores"] = decision["scores"]
            self.row["picks"] = dict(actor=decision["selected"])
            ack = self.live(["release",self.ticket,decision["selected"]])
            self.motor = ack["motor"]
            # The remaining controls can never change the release.
            self.alternatives(picture(raw))
            return decision["selected"]
        else:
            raise ValueError("out of phase")

    def alternatives(self,goal):
        target,weight = optics.compare(self.live.last,goal)
        moves = torch.tensor(self.options,dtype=torch.float32)
        choices = self.row["picks"]
        d = world_check.robust_y(target,weight).sign().item()
        if d and self.simple:
            choices["last"] = int((moves[:,3]*(d*self.simple)).argmax())
        else:
            choices["last"] = 0
        self.row["last_known"] = bool(d and self.simple)
        controls = {**self.models,**{k:self.models["actor"] for k in ("current","fixed","swapped")}}
        for k,(net,_) in controls.items():
            if k=="actor":
                continue
            state = net.begin(optics.expose(self.evidence[0][0] if k!="current" else self.live.last))
            duration = moves.new_tensor([.12])
            if k!="current":
                for before,a,after,dt in self.evidence:
                    command = torch.tensor([a],dtype=torch.float32)
                    if k=="swapped":
                        command = world_check.reverse(command)
                    pred = net.forecast(state,command,duration)
                    y,w = optics.compare(before,after)
                    state,_ = net.learn(state,pred,y,w,optics.expose(after),moves.new_tensor([dt]),
                                        write=k!="fixed")
            scores = [net.forecast(state,a[None],duration).compare(target,weight,net.c.evidence).score
                      for a in moves]
            choices[k] = int(torch.cat(scores).argmax())


def grade(answers,records):
    if len(records)!=2*len(answers["rows"]):
        raise ValueError("every setup must have two decisions")
    per_pair = []
    totals = defaultdict(int)
    passed = defaultdict(int)
    for i,entry in enumerate(answers["rows"]):
        pair = records[2*i:2*i+2]
        probes = entry["probes"]
        for r,p in zip(pair,probes):
            if (r["received"]!=4 or r["history"][-1]!=p["proof"] or
                    (r["picks"]["actor"]==p["index"])!=p["correct"]):
                raise ValueError("different physical event")
        stable = entry["spread"]>=1 and max(entry["setup"],*(p["entry"] for p in probes))<=.4
        exact = bool(entry["matched"])
        context_equal = (pair[0]["history"]==pair[1]["history"] and pair[0]["start"]==pair[1]["start"])
        if probes[0]["index"]==probes[1]["index"]:
            raise ValueError("pair is not a real intervention")
        success = {k:sum(r["picks"][k]==p["index"] for r,p in zip(pair,probes)) for k in pair[0]["picks"]}
        realized = sum(p["to_goal"]<p["to_other"] for p in probes)
        close = sum(p["to_goal"]<=.40 and p["to_goal"]<p["to_other"] for p in probes)
        success.update(physical=realized,close=close)
        for key,n in success.items():
            totals[key] += n
            passed[key] += int(n==2)
        per_pair.append(dict(stable=stable,matched=exact,context_equal=context_equal,
                             inferred=sum(r["last_known"] for r in pair),success=success))
    subsets = {}
    for kind in ("stable","matched","context_equal"):
        subset = [p for p in per_pair if p[kind] and p["stable"]]
        subsets[kind] = dict(pairs=len(subset),
                             both={k:sum(p["success"][k]==2 for p in subset) for k in totals})
    return dict(attempts=len(records),pairs=len(per_pair),right=dict(totals),both=dict(passed),
                subsets=subsets,per_pair=per_pair)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("records",type=Path)
    p.add_argument("actor",type=Path)
    p.add_argument("replica",type=Path)
    p.add_argument("plain",type=Path)
    p.add_argument("whole",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actors = {}
    for key in ("actor","replica","plain","whole"):
        net,data = world_fit.load(getattr(args,key))
        actors[key] = (net,data["digest"])
    ref = Referee(actors)
    for line in sys.stdin:
        if len(line)>70000:
            raise ValueError("oversized evidence")
        event = json.loads(line)
        if event==["done"]:
            if ref.live is not None:
                raise ValueError("unfinished trial")
            break
        choice = ref.event(*event)
        if choice is not None:
            print(choice,flush=True)
    else:
        raise EOFError("incomplete physical trial")
    with args.records.open("x") as f:
        f.write(encode(dict(models={k:v[1] for k,v in actors.items()},records=ref.records)))


if __name__=="__main__":
    main()
