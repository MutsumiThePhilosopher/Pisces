"""One continuous N02 experiment. Public inputs only, over the normal N01 owner.

The isolated window has the tools. This driver accepts observations, commits
the proposal before the click, and sends only one index (or abstains). It
cannot inspect file modes, SQL tables, or an unselected outcome.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import torch

from . import conjecture,theory,world_fit
from .basis import Cut
from .cooperation import Client,record,require
from .world_loop import Condition


FILES = conjecture.Problem(
    "同一台电脑上由同一个用户检查刚整理的目录，期间只改名或新建副本，不改已有文件的权限",
    "打开文件阅读",("路径","摘要","文件系统节点号","长度"))
LOANS = conjecture.Problem(
    "图书室盘点期间，馆藏有些已经借出，期间更换了标签，没有发生借还",
    "为同一个人申请外借，检查是否可以办理",("作品编号","题名","馆藏条码","书架标签"))
FIRST_NOTE = "只要文件内容一样，就可以随便替换。"
WAIT = [0.]*7


def receive():
    line = sys.stdin.readline(70000)
    require(line.endswith("\n"),"missing result")
    return json.loads(line)


class Teacher:
    def __init__(self,backbone,readings):
        self.frozen = conjecture.Frozen(backbone) if backbone else None
        self.known = {}
        if readings:
            for item in json.loads(readings.read_bytes())["suggestions"]:
                self.known[item["prompt"]] = item

    def __call__(self,packet):
        key = sha256(packet["text"].encode()).hexdigest()
        if key in self.known:
            response = dict(self.known[key],from_prior_run=True)
        else:
            require(self.frozen is not None,"no corresponding archived forward")
            response = dict(self.frozen(packet["text"]),from_prior_run=False)
        require(key==response["prompt"],"prompt identity changed")
        return response


class Case:
    def __init__(self,client,teacher,method="bridge"):
        self.call = client
        self.teacher = teacher
        self.attempts = []
        self.suggestions = []
        self.corrections = []
        self.details = {}
        self.method = method
        self.last_seen = None

    def add(self,*args):
        return self.call("study",*args)

    def begin(self,context,problem):
        self.problem = problem
        self.context = context
        self.add("scope",context,self.now,1,problem.scope,problem.action,list(problem.fields))

    def consider(self,options):
        packet = self.add("prepare",self.context,options)
        answer = self.teacher(packet)
        self.suggestions.append(answer)
        uid = "candidate-"+str(len(self.suggestions))
        self.add("submit",self.context,uid,self.now,options,packet["ticket"],answer["model"],answer["text"])
        parsed = conjecture.parse(self.problem,answer["text"])
        col = parsed[0] if parsed else None
        print("proposal",self.context,col,round(answer["seconds"],2),file=sys.stderr,flush=True)
        return uid,col

    def revise(self,uid,col,options):
        prior = []
        for index in range(3):
            if not col:
                return None
            reviewed = self.add("review",self.context,512,None)
            verdict = next(item for item in reviewed if item["field"]==col)
            self.corrections.append(dict(scope=self.context,basis=uid,check=verdict))
            if verdict["state"]=="consistent_here":
                tested = "local-"+uid
                self.add("test",tested,self.now,uid)
                return tested
            if not verdict["contradictions"] or index==2:
                break
            prior.append(uid)
            uid,col = self.consider(dict(options,retry=prior))
        return None

    def prepare(self,stage,raw,rows):
        if stage=="first":
            self.call("begin",raw)
            self.begin("S",FILES)
            self.call("evidence",record("guide",self.now,content=FIRST_NOTE,audience=("self","peer")))
            self.add("prior","S","prior",self.now,"摘要","guide")
        else:
            # A newly presented display is an observed transition, never
            # an unlogged replacement of the actor's current image.
            tid = self.call("predict",[WAIT],.12)["ticket"]
            self.call("release",tid,0)
            self.call("receipt",tid,WAIT,raw,self.onset-self.last_seen)
        if stage=="correction":
            opts = dict(note="guide")
            self.changed = self.revise(*self.consider(opts),opts)
            self.call("evidence",record("withdraw",self.now,kind="receipt",cuts=(Cut("guide"),)))
            self.details["past"] = self.call("occurrence","guide","self",None)["content"]==FIRST_NOTE
            self.details["peer_saw_withdrawal"] = self.call("occurrence","withdraw","peer",None) is not None
        if stage=="available":
            self.begin("T",LOANS)
            self.options = dict(bridge=self.changed) if self.changed else {}
            if self.method=="retrieve":
                self.options = dict(retrieve="S")
            elif self.method=="model":
                self.options = {}
            if self.method!="columns":
                self.suggestion = self.consider(self.options)
        if stage=="relabelled":
            if self.method=="columns":
                outcome = self.add("enumerate",self.context,"by-inspection",self.now,512)
                self.details["enumeration"] = outcome
                self.transferred = "by-inspection" if outcome["status"]=="one_supported" else None
            else:
                self.transferred = self.revise(*self.suggestion,self.options)
        ids = []
        for i,row in enumerate(rows):
            uid = stage+str(i)
            self.add("row",self.context,uid,self.now,row,
                     ["self","peer"] if stage=="first" else ["self"])
            ids.append(uid)
        return ids

    def decision(self,stage):
        if stage in ("copy","renamed"):
            return "prior"
        if stage in ("correction","changed"):
            return self.changed
        if stage=="relabelled":
            return self.transferred
        return None

    def step(self,i,stage,raw,rows,actions):
        self.now = 10+i
        self.onset = monotonic()
        targets = self.prepare(stage,raw,rows)
        basis = self.decision(stage)
        test = len(actions)==1 and not basis
        attrs = [asdict(Condition(theory.key("S","摘要"),1))] if basis=="prior" else []
        sealed = self.call("predict",actions,.12,[],attrs)
        ticket = sealed["ticket"]
        result = None
        if basis:
            result = self.add("protect",ticket,self.context,basis,targets)
            chosen = result["choice"]
        elif test:
            chosen = 0
        else:
            self.call("cancel",ticket)
            chosen = None
        log = dict(stage=stage,predictions=sealed["forecasts"],chosen=chosen,examiner=test,
                   decision=result)
        self.attempts.append(log)
        if chosen is None:
            print(-1,flush=True)
            require(receive()==["abstained"],"unexpected dispatch")
            self.last_seen = self.onset
            return
        sent = self.call("release",ticket,chosen)
        print(chosen,flush=True)
        tag,frame,elapsed,which,ok = receive()
        self.last_seen = monotonic()
        require(tag=="observed" and which==chosen and type(ok)==bool,"unexpected physical outcome")
        if stage=="correction" and self.call.trail:
            self.details["resume"] = self.call.restore()
        state = self.call("receipt",ticket,sent["motor"],frame,self.last_seen-self.onset)
        log.update(actual=ok,score=state["score"],received=state["received"],tool_seconds=elapsed,
                   between_frames=self.last_seen-self.onset)
        if stage=="copy":
            # A second, unissued plan is still conditional on the old rule.
            preview = self.call("predict",actions,.12)
            plan = self.add("protect",preview["ticket"],self.context,basis,targets)
            require(plan["choice"] is not None,"lost old plan before the counterexample")
        update = self.add("result",self.context,"seen-"+stage,self.now,targets[chosen],ok,None)
        if stage=="copy":
            require(update["ticket"] is None,"counterexample left the next plan live")
            require(update["rebuilt"]>0 and not update["stale"],"failed to revise prior credit")
            new = self.call("predict",actions,.12)
            self.details.update(rebuilt=update["rebuilt"],different_hidden=state["state"]!=update["state"],
                                new_forecast=new["forecasts"]!=preview["forecasts"],
                                old_prediction=plan["results"],old_cancelled=True,
                                peer_missing_rename=self.call("occurrence","renamed0","peer",None) is None)
            self.call("cancel",new["ticket"])

    def run(self):
        for i,stage in enumerate(("first","renamed","copy","correction","changed","independent",
                                  "available","borrowed","relocate","relabelled")):
            kind,label,raw,rows,actions = receive()
            require(kind=="screen" and stage==label and len(rows)==len(actions),"bad display")
            self.step(i,stage,raw,rows,actions)
        require(receive()==["complete"],"unfinished sequence")
        return dict(method=self.method,suggestions=self.suggestions,reviews=self.corrections,attempts=self.attempts,
                    summary=self.details,end=self.call("status"))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--trail",type=Path)
    parser.add_argument("--backbone",type=Path)
    parser.add_argument("--readings",type=Path)
    parser.add_argument("--method",choices=("model","retrieve","bridge","columns"),default="bridge")
    cfg = parser.parse_args()
    start = monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    actor,info = world_fit.load(cfg.weights)
    teacher = Teacher(cfg.backbone,cfg.readings)
    torch.set_num_threads(3 if cfg.trail else 1)
    client = Client(cfg.weights,actor,info["digest"],cfg.trail)
    try:
        result = Case(client,teacher,cfg.method).run()
    finally:
        client.close()
    result.update(live=bool(teacher.frozen),elapsed=monotonic()-start)
    with cfg.destination.open("x") as f:
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),file=f)
