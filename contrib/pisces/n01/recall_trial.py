"""Real choice through the ordinary Session API. Comparators run after release.

The acting Session keeps only the latest field and recurrent state. The
external examiner retains the demonstration to supply a goal and to compute
controls. It can never issue a physical command through this worker.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from . import optics,recall,world_fit
from .__main__ import picture
from .cooperation import Client,require
from .joint_trace import encode
from .recall_check import lookup,pixel,score_given


@torch.inference_mode()
def compare(net,frames,motors,delays,options,target):
    """Re-create the pre-choice memory, without the final live receipt."""
    n = len(options)
    require(len(motors)==n+1 and len(frames)==n+2,"wrong interaction history")
    images = [picture(frame) for frame in frames]
    views = [net.expose(im) for im in images]
    s = net.begin(views[0])
    dt = torch.tensor([.12])
    actions = torch.tensor([motors],dtype=torch.float32)
    positions = torch.tensor([options],dtype=torch.float32)
    for i,act in enumerate(actions.unbind(1)):
        pred = net.forecast(s,act,dt)
        y,w = optics.compare(images[i],images[i+1])
        s,_ = net.learn(s,pred,y,w,views[i+1],torch.tensor([delays[i]]))
    goal = picture(target)
    reference = [optics.compare(images[-1],goal)]
    choices = {}
    for arm in ("full","flat","displaced","without","recent"):
        score = score_given(net,s,positions,None,reference,arm)
        choices[arm] = score.flatten().tolist()
    # These controls have privileged knowledge of the original visit index.
    # They have access to raw archive images outside the acting Session.
    which = next(i for i,x in enumerate(frames[1:n+1]) if x==target)
    earlier = recall.keyhole(views[which],actions[:,which])[:,None]
    current = torch.stack([recall.keyhole(views[-1],act) for act in positions.unbind(1)],1)
    keys = net.index.encode(current.flatten(0,1)).unflatten(0,(1,n))
    choices.update(pixel=pixel(earlier,current).flatten().tolist(),
                   key=pixel(net.index.encode(earlier[:,0])[:,None],keys).flatten().tolist())
    retrieved,slot = lookup(net,s,net.expose(goal)[:,None],positions)
    choices["retrieved"] = retrieved.flatten().tolist()
    return dict(bytes=net.footprint(s),controls=choices,grounding=which,matched=int(slot[0,0])==which)


class Episode:
    def __init__(self,path,net,revision,trail):
        self.net = net
        self.agent = Client(path,net,revision,trail)
        self.row = {}
        self.frames,self.motors,self.elapsed = [],[],[]

    def begin(self,raw):
        self.agent("begin",raw)
        self.frames.append(raw)

    def command(self,cmd):
        self.motors.append(cmd)
        self.ticket = self.agent("predict",[cmd],.12)["ticket"]
        self.agent("release",self.ticket,0)

    def observed(self,raw,elapsed):
        self.agent("receipt",self.ticket,self.motors[-1],raw,elapsed)
        self.frames.append(raw)
        self.elapsed.append(elapsed)

    def options(self,commands):
        self.actions = commands
        self.before = self.agent("predict",commands,.12)
        self.ticket = self.before["ticket"]

    def target(self,raw):
        response = self.agent("goal",self.ticket,raw,None)
        self.target_frame = raw
        pick = response["selected"]
        self.action = self.agent("release",self.ticket,pick)["motor"]
        self.row.update(pick=pick,scores=response["scores"],forecasts=self.before["forecasts"])
        return pick

    def executed(self,raw,elapsed):
        trace = self.agent.restore() if self.agent.trail else None
        out = self.agent("receipt",self.ticket,self.action,raw,elapsed)
        require(out["received"]==len(self.motors)+1 and out["replay_bytes"]==0,
                "unplanned receipt or additional replay retention")
        report = compare(self.net,self.frames,self.motors,self.elapsed,self.actions,self.target_frame)
        require(report["controls"]["full"]==self.row["scores"],"unfaithful offline control")
        # This digest is computed by the examiner after release. Wall delays
        # vary even when the two agents see byte-identical pictures and goals.
        inputs = encode([self.frames,self.motors,self.actions,self.target_frame]).encode()
        self.row.update(report,stimulus=sha256(inputs).hexdigest(),trace=trace,
                        received=out["received"],retained=out["storage"],
                        realized=out["score"])


def grade(answers,records):
    require(len(answers["rows"])==len(records)>0,"incomplete delivery")
    rows = []
    for a,r in zip(answers["rows"],records):
        require(r["pick"]==a["choice"] and r["grounding"]==a["prior"],"mismatched evidence")
        info = {k:max(range(len(v)),key=v.__getitem__)==a["index"] for k,v in r["controls"].items()}
        require(info["full"]==(r["pick"]==a["index"]),"inconsistent choice")
        info.update(actual=a["touched"]<=.2,position=a["old"]==a["index"],bytes=r["bytes"])
        if "matched" in r:
            info["matched"] = r["matched"]
        rows.append((a,info))
    def count(group):
        cases = [v for a,v in rows if group(a)]
        return dict(n=len(cases),**{k:sum(v[k] for v in cases) for k in rows[0][1]})
    out = dict(all=count(lambda a:True),stable=count(lambda a:a["valid"]),
               changed=count(lambda a:a["valid"] and a["change"]),
               stayed=count(lambda a:a["valid"] and not a["change"]))
    for v in ("same","own","external"):
        out[v] = count(lambda a:a["valid"] and a["treatment"]==v)
    for n in (4,5,6):
        out[str(n)] = count(lambda a:a["valid"] and a["count"]==n)
    if all("verified" in a for a,_ in rows):
        out.update(verified=count(lambda a:a["verified"]),
                   moved_verified=count(lambda a:a["verified"] and a["change"]),
                   fixed_verified=count(lambda a:a["verified"] and not a["change"]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("--trail",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,meta = world_fit.load(args.weights)
    cases = []
    current = None
    try:
        for line in sys.stdin:
            require(len(line)<70000,"oversized observation")
            op,*data = json.loads(line)
            if op=="done":
                require(current is None and cases,"unfinished history")
                break
            require(op in ("begin","command","observed","options","target","executed"),"unknown event")
            if op=="begin":
                require(current is None,"incompatible history")
                current = Episode(args.weights,net,meta["digest"],args.trail if not cases else None)
            response = getattr(current,op)(*data)
            if response is not None:
                print(response,flush=True)
            if op=="executed":
                cases.append(current.row)
                current.agent.close()
                current = None
        else:
            raise EOFError("missing end")
    finally:
        if current is not None:
            current.agent.close()
    with args.records.open("x") as out:
        out.write(encode(dict(models=dict(actor=meta["digest"]),records=cases)))


if __name__=="__main__":
    main()
