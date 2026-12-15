"""Continue a verified file, library and renewal trajectory with two different institutions.

The independent UI service accepts only one actual choice at a time.
Do not begin constructing a prediction until the earlier impression is sealed.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import torch

from . import evidence_audit,reference_cache,world_fit
from .__main__ import playback
from .cooperation import require
from .evidence_run import WAIT,receive
from .exchange_session import Linked
from .joint_trace import Trajectory


class Chain:
    def __init__(self,*roots):
        self.roots = roots
        self.parent = "0"*64

    def scan(self):
        for root in self.roots:
            for request,response,head in evidence_audit.pairs(root):
                yield "input",request
                yield "output",response
                self.parent = head


class Study:
    def __init__(self,args):
        self.args = args
        self.net,self.meta = world_fit.load(args.weights)
        self.revision = self.meta["digest"]
        self.reader = Linked(reference_cache.Live(args.model,threads=3),args.adapter)
        self.trace = Trajectory(args.home)
        self.active,prior = playback(self.net,self.revision,Chain(*args.prefix),reader=self.reader)
        parent = json.loads(args.report.read_bytes())
        require(prior==parent["replay"] and self.active.status()==parent["end"]
                and not parent["end"]["ticket"],"wrong earlier experiments")
        self.proof = prior
        self.call("status")
        self.now = self.active.owner.version
        self.restarts = []
        self.observed = []
        self.last = monotonic()

    def call(self,*args):
        request = self.trace.append("input",list(args))
        response = self.active(request)
        return self.trace.append("output",response)

    def study(self,*args):
        return self.call("study",*args)

    def reboot(self):
        before = self.active.status()
        restored,proof = playback(self.net,self.revision,Chain(*self.args.prefix,self.args.home),
                                  reader=self.reader)
        require(restored.status()==before and not proof["replayed_effects"],"divergent history")
        self.active = restored
        self.restarts.append(proof)
        return proof

    def observe(self,context,count):
        tag,title,fields,confirmed = receive()
        require(tag=="visible" and len(fields)==len(confirmed),"invalid observed table")
        tag,stage,image,rows,actions = receive()
        arrived = monotonic()
        require(tag=="screen" and stage=="apply" and len(rows)==len(actions)==count,"unknown surface")
        hold = self.call("predict",[WAIT],.12)["ticket"]
        self.call("release",hold,0)
        self.call("receipt",hold,WAIT,image,arrived-self.last)
        self.now += 1
        self.study("scope",context,self.now,self.now,"当前操作窗口",title,fields)
        subject = context+"-anchor"
        key = context+"-present"
        self.study("row",context,subject,self.now,confirmed,["self"])
        self.study("result",context,key,self.now,subject,True,None)
        targets = []
        for i,row in enumerate(rows):
            candidate = context+"-option-"+str(i)
            self.study("row",context,candidate,self.now,row,["self"])
            targets.append(candidate)
        return (arrived,key,targets,actions,sha256(image.encode()).hexdigest(),
                sha256(json.dumps([title,fields,confirmed,rows,actions]).encode()).hexdigest())

    def visit(self,n,source=None):
        context = "trial-"+str(n)
        arrival,key,targets,actions,frame,seen = self.observe(context,1 if source is None else 2)
        planned = self.call("predict",actions,.12)
        ticket = planned["ticket"]
        output = dict(context=context,official=seen,frame=frame,forecast=planned["forecasts"])
        if source is None:
            index = 0
        else:
            prediction = self.study("anticipate",ticket,source,context,key,targets,1,self.args.mode)
            index = prediction["choice"]
            output.update(prediction=prediction)
        link = self.study("pair",ticket,context,targets)
        require(link["subject"]==targets[index],"binding changed")
        permit = self.call("release",ticket,index)
        output["decision_seconds"] = monotonic()-arrival
        print(index,flush=True)
        tag,raw,latency,selected,ok = receive()
        self.last = monotonic()
        require(tag=="observed" and selected==index and type(ok)==bool,"uncertain receipt")
        if self.args.restart and n==1:
            self.reboot()
        receipt = self.study("receipt",ticket,permit["motor"],raw,self.last-arrival,self.now,ok)
        require(receipt["eligible"] and receipt["subject"]==targets[index],"wrong receipt")
        output.update(choice=index,ok=ok,tool_seconds=latency,operation=receipt["observed"])
        self.observed.append(output)
        if source is None:
            uid = context+"-state"
            output["memory"] = self.study("retain",uid,self.now,context,key,[receipt["observed"]],0)
            print("sealed",flush=True)
            return uid
        print("trial",n,"choice",index,"result",ok,file=sys.stderr,flush=True)

    def run(self):
        for j in range(self.args.pairs*2):
            impression = self.visit(2*j)
            self.visit(2*j+1,impression)
        require(receive()==["complete",len(self.observed)],"unobserved effects")
        matched = []
        for i in range(0,len(self.observed),4):
            earlier,a,other,b = self.observed[i:i+4]
            require(a["official"]==b["official"] and earlier["official"]==other["official"]
                    and earlier["ok"]!=other["ok"],"unmatched prior experience or later alternatives")
            matched.append(dict(equal_frames=a["frame"]==b["frame"],changed=a["choice"]!=b["choice"],
                                solved=a["ok"] and b["ok"]))
        end = self.active.status()
        check = self.reboot()
        return dict(earlier=self.proof,version=self.reader.version,visits=self.observed,
                    mode=self.args.mode,matched=matched,end=end,replay=check,restarts=self.restarts[:-1])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights","model","adapter","report","home","summary"):
        p.add_argument(name,type=Path)
    p.add_argument("--prefix",type=Path,nargs="+",required=True)
    p.add_argument("--pairs",type=int,choices=(1,2),default=1)
    p.add_argument("--mode",choices=("latent","cut","retrieval","structured","forecast","combined"),required=True)
    p.add_argument("--restart",action="store_true")
    return p


if __name__=="__main__":
    args = parser().parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    start = monotonic()
    result = Study(args).run()
    with args.summary.open("x") as f:
        print(json.dumps(dict(result,elapsed=monotonic()-start),ensure_ascii=False,allow_nan=False,indent=2),file=f)
