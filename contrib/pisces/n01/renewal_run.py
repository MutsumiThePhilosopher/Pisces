"""Continue a verified physical Session into an unannounced condition-learning episode.

Both old and new receipts inhabit one history. A fresh trajectory segment
starts by re-checking the parent state. Playback does not call a model or a
tool: the exact semantic proposal is input, not a reason to run it again.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import torch

from . import backbone,evidence_audit,investigation_reader,reference_cache,world_fit
from .__main__ import playback
from .cooperation import require
from .evidence_run import WAIT,receive
from .joint_trace import Trajectory


class Segments:
    def __init__(self,prefix,branch=None):
        self.prefix = prefix
        self.branch = branch
        self.parent = "0"*64

    def scan(self):
        for root in [self.prefix,self.branch]:
            if root is not None:
                for request,response,head in evidence_audit.pairs(root):
                    yield "input",request
                    yield "output",response
                    self.parent = head


class Semantic:
    def __init__(self,model,prior):
        self.saved = {}
        self.version = None
        if prior:
            archive = json.loads(prior.read_bytes())
            self.version = archive["version"]
            self.saved = {item["reply"]["prompt"]:item["reply"] for item in archive["tries"]}
        self.base = None
        self.root = model

    def propose(self,packet):
        prompt = packet["text"]
        key = sha256(prompt.encode()).hexdigest()
        if key in self.saved:
            item,called = self.saved[key],False
        else:
            if self.root is None:
                raise ValueError("missing proposal for this exact evidence")
            try:
                if self.base is None:
                    processor,brain,spec = backbone.load(self.root,threads=3)
                    self.base = processor,brain
                    self.version = spec["revision"]
                torch.set_num_threads(3)
                item = investigation_reader.propose(*self.base,prompt,142)
                called = True
            finally:
                torch.set_num_threads(1)
        require(item["prompt"]==key,"semantic question changed")
        return dict(item,live=called,model=self.version+"-"+backbone.file_id(investigation_reader.__file__))


class Continuation:
    def __init__(self,args):
        self.args = args
        self.core,meta = world_fit.load(args.weights)
        self.revision = meta["digest"]
        parent = json.loads(args.initial.read_bytes())
        self.active,info = playback(self.core,self.revision,Segments(args.prefix))
        require(self.active.status()==parent["end"] and not parent["end"]["ticket"],"incorrect prefix")
        self.earlier = info
        self.now = self.active.owner.version+1
        self.log = Trajectory(args.home)
        self.intellect = Semantic(args.model,args.prior)
        self.reader = None
        self.search = None
        if args.mode=="semantic":
            self.reader = reference_cache.Live(args.model,threads=3)
            self.active.reader = self.reader
            torch.set_num_threads(1)
        self.proposals = []
        self.decisions = []
        self.latest = None
        self.stopped = False
        self.restore = None
        self.last = monotonic()
        require(self.call("status")==parent["end"],"state lost between segments")

    def call(self,*request):
        row = self.log.append("input",list(request))
        return self.log.append("output",self.active(row))

    def study(self,*args):
        return self.call("study",*args)

    def think(self,targets,rounds):
        past = None
        for _ in range(rounds):
            question = self.study("inquire",targets,past)
            if question["status"]!="open":
                return None
            result = self.intellect.propose(question)
            uid = "idea-"+str(len(self.proposals))
            examination = self.study("suggest",uid,self.now,targets,past,question["ticket"],
                                     result["model"],result["text"])["check"]
            self.proposals.append(dict(uid=uid,reply=result,check=examination))
            print(uid,"fresh",result["live"],examination["admissible"],
                  str(examination["message"])[:90],file=sys.stderr,flush=True)
            if examination["admissible"]:
                self.latest = uid
                return uid
            past = uid
        return None

    def reboot(self):
        old = self.call("status")
        require(old["release"] is not None,"effect must be in flight")
        self.active,self.restore = playback(self.core,self.revision,Segments(self.args.prefix,self.args.home),
                                            reader=self.reader)
        require(self.call("status")==old,"different state on restoration")

    def step(self,i,stage,raw,rows,actions):
        arrived = monotonic()
        gap = arrived-self.last
        self.now += 1
        request = self.call("predict",[WAIT],.12)["ticket"]
        self.call("release",request,0)
        self.call("receipt",request,WAIT,raw,gap)
        targets = ["r-"+str(i)+"-"+str(k) for k in range(len(rows))]
        for key,values in zip(targets,rows,strict=True):
            self.study("row","renewal",key,self.now,values,["self"])
        test = stage=="discover"
        if test:
            if self.args.mode!="free":
                try:
                    if self.reader:
                        torch.set_num_threads(3)
                    self.search = self.study("search","search-1",self.now,targets,self.args.cost,self.args.mode)
                finally:
                    torch.set_num_threads(1)
                if self.search["status"]=="ranked":
                    self.latest = "search-1"
            elif not self.think(targets,3):
                self.stopped = True
        plan = self.call("predict",actions,.12)
        ticket = plan["ticket"]
        advice = None
        if stage=="observe" and len(rows)==1:
            choice = 0
        elif not self.latest or self.stopped:
            self.call("cancel",ticket)
            choice = None
        else:
            advice = self.study("experiment",ticket,self.latest,targets,test)
            choice = advice["choice"]
        data = dict(stage=stage,choice=choice,advice=advice,forecast=plan["forecasts"],gap=gap)
        self.decisions.append(data)
        if choice is None:
            print(-1,flush=True)
            require(receive()==["abstained"],"unrequested action")
            self.last = arrived
            return
        binding = self.study("pair",ticket,"renewal",targets)
        require(binding["subject"]==targets[choice],"mismatched measurement")
        authorization = self.call("release",ticket,choice)
        print(choice,flush=True)
        tag,image,elapsed,selected,ok = receive()
        self.last = monotonic()
        require(tag=="observed" and selected==choice and type(ok)==bool,"uncertain effect")
        if test:
            self.reboot()
        out = self.study("receipt",ticket,authorization["motor"],image,self.last-arrived,self.now,ok)
        require(out["eligible"] and out["subject"]==targets[choice],"unobserved result")
        data.update(success=ok,physical=out["received"],latency=elapsed,full_seconds=self.last-arrived)
        if self.latest:
            data["revision"] = self.study("explain",self.latest,targets)

    def run(self):
        label,spec = receive()
        require(label=="setup","no observable schema")
        self.study("scope","renewal",self.now,self.now,spec["scope"],spec["action"],spec["fields"])
        for i,phase in enumerate(("observe","observe","observe","discover","apply","apply")):
            tag,stage,raw,rows,motor = receive()
            require(tag=="screen" and stage==phase and len(rows)==len(motor),"different service")
            self.step(i,stage,raw,rows,motor)
        tag,received = receive()
        require(tag=="complete" and received==sum(r["choice"] is not None for r in self.decisions),
                "tool effects mismatched")
        terminal = self.call("status")
        reproduced,info = playback(self.core,self.revision,Segments(self.args.prefix,self.args.home),
                                   reader=self.reader)
        require(reproduced.status()==terminal,"incomplete recovery")
        return dict(earlier=self.earlier,mode=self.args.mode,search=self.search,
                    proposals=self.proposals,decisions=self.decisions,
                    dispatches=received,restore=self.restore,replay=info,end=terminal)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("weights","prefix","initial","home","summary"):
        p.add_argument(field,type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--mode",choices=("free","uniform","semantic"),default="free")
    p.add_argument("--cost",type=float,default=.01)
    p.add_argument("--prior",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = monotonic()
    result = Continuation(args).run()
    with args.summary.open("x") as f:
        print(json.dumps(dict(result,elapsed=monotonic()-begin),ensure_ascii=False,allow_nan=False,indent=2),file=f)
