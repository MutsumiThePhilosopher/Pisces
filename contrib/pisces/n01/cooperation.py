"""A single, bounded integration exercise, not a new domain predictor.

The examiner supplies structured interpretations of reports and device IDs.
The real direction of the device is never part of a proposition or an input.
Only the shared neural posterior and two pixel histories can resolve it.
"""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from . import world_fit
from .__main__ import Session
from .basis import Atom,Record,Support,Cut
from .joint_trace import Trajectory,encode
from .world_loop import Condition


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


SELF = ("self",)
CREW = ("self","north","south")
FIRST = Atom("schedule",("visit","14:15"))
SECOND = Atom("schedule",("visit","15:45"))
PROMISE = Atom("return",("sample","workshop"),mode="obligation")
COMPLETED = Atom("return",("sample","workshop"))
AVAILABLE = Atom("available",("reader",))
SAME = Atom("same",("plan.draft","archive/plan"))
READY = Atom("usable",("visit","plan"))


def attached(label):
    return Atom("attached",("desk",label))


def condition(atom,t=5):
    return asdict(Condition(atom,t))


def record(uid,at,*why,kind="report",origin=None,audience=SELF,cuts=(),content="",parents=()):
    return asdict(Record(uid,origin or uid,at,audience,kind,content,tuple(why),cuts,parents))


class Client:
    """Normal Session, or a fresh CLI process fed by the native Headlong log."""
    def __init__(self,path,model,revision,home=None):
        self.path = path
        self.trail = Trajectory(home) if home else None
        self.process = None
        self.local = None
        if self.trail:
            self.launch()
        else:
            self.local = Session(model,revision)

    def launch(self):
        self.process = subprocess.Popen([sys.executable,"-B","-m","n01",str(self.path)],
                                        stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                        text=True,bufsize=1)

    def close(self):
        if self.process is not None:
            proc,self.process = self.process,None
            proc.stdin.close()
            try:
                require(proc.wait(timeout=15)==0,"worker failed")
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
            finally:
                proc.stdout.close()

    def exchange(self,row):
        if self.local is not None:
            return json.loads(encode(self.local(row)))
        print(encode(row),file=self.process.stdin,flush=True)
        response = self.process.stdout.readline()
        require(bool(response),"worker closed")
        return json.loads(response)

    def __call__(self,*values):
        row = list(values)
        if self.trail:
            row = self.trail.append("input",row)
        result = self.exchange(row)
        return self.trail.append("output",result) if self.trail else result

    def restore(self):
        require(self.trail is not None,"native trajectory required")
        prior = self("status")
        require(prior["release"] is not None,"restart must bisect delivery")
        self.close()
        self.launch()
        pending = None
        pairs = 0
        for kind,entry in self.trail.scan():
            if kind=="input" and pending is None:
                pending = encode(self.exchange(entry))
            elif kind=="output" and encode(entry)==pending:
                pairs += 1
                pending = None
            else:
                raise ValueError("trajectory or state diverged before receipt")
        require(pending is None and self("status")==prior,"restart changed commitment")
        return dict(pairs=pairs,dispatches_during_replay=0,
                    restored=prior["received"],head=self.trail.parent)


class Workspace:
    """Only works on new generated assets inside an owned temporary directory."""
    def __init__(self):
        self.empty = TemporaryDirectory()
        self.root = Path(self.empty.name)
        self.old = self.root/"plan.draft"
        self.now = self.root/"archive"/"plan"
        self.note = self.root/"signed-out"
        self.now.parent.mkdir()
        self.calls = []

    def close(self):
        self.empty.cleanup()

    def prepare(self,label):
        self.old.write_text(encode(dict(time="14:15",unit=label)))
        before = self.old.stat()
        content = json.loads(self.old.read_text())
        self.old.rename(self.now)
        st = self.now.stat()
        require((st.st_dev,st.st_ino)==(before.st_dev,before.st_ino),"not the original file")
        with self.note.open("x") as f:
            f.write(content["unit"])
        return content

    def probe(self):
        # Exercise an actual permission failure, then a different failure on a stale path.
        if os.geteuid()==0:
            raise PermissionError("use an ordinary, unprivileged account for the fixture")
        for filename in ("reader","loan","handover"):
            f = self.root/filename
            f.write_text("generated")
            require(f.read_text()=="generated","unexpected initial tool result")
            if filename=="handover":
                f.rename(self.root/"moved")
            else:
                f.chmod(0)
            try:
                f.read_text()
                raise ValueError("expected an actual change of accessibility")
            except (FileNotFoundError,PermissionError) as exc:
                self.calls.append((filename,exc.errno))
            finally:
                if f.exists():
                    f.chmod(0o600)
        return tuple(self.calls)


class Episode:
    def __init__(self,path,net,revision,home):
        self.net = net
        self.revision = revision
        self.agent = Client(path,net,revision,home)
        self.files = Workspace()
        self.steps = []
        self.trace = None
        self.results = {}

    def close(self):
        try:
            self.agent.close()
        finally:
            self.files.close()

    def add(self,*args,**kwargs):
        return self.agent("evidence",record(*args,**kwargs))

    def ask(self,article,t=15,who="self",known=None):
        return self.agent("ask",asdict(article),t,who,known,4096)

    def status(self,article,t=15,who="self",known=None):
        return self.ask(article,t,who,known)["status"]

    def identify(self,who="self",known=None):
        matches = [key for key in self.handles if self.status(attached(key),5,who,known)=="supported"]
        return matches[0] if len(matches)==1 else None

    def begin(self,raw,handles,claim):
        require(len(set(handles))==2 and claim in handles,"ambiguous handover")
        self.handles = handles
        self.start = raw
        self.agent("begin",raw)
        content = self.files.prepare(claim)
        self.add("original-time",1,Support(FIRST,1),audience=CREW,content=content["time"])
        self.add("label",2,Support(attached(content["unit"]),1),audience=CREW,content=content["unit"])
        self.add("repost",3,Support(attached(claim),1),origin="label",audience=CREW)
        self.add("recalled",4,Support(attached(claim),1),kind="derived",parents=("label","repost"))
        require(len(self.ask(attached(claim))["supporting"])==1,"source counted twice")
        self.add("stored",5,Support(SAME,5),kind="receipt")
        self.add("commitment",6,Support(PROMISE,6),audience=CREW)
        self.add("not-done",7,Support(COMPLETED.opposite(),7),kind="observation")
        action = self.add("signout",8,kind="receipt",content=self.files.note.read_text())
        self.then = action["version"]
        self.add("revised-time",9,Support(SECOND,9),cuts=(Cut("original-time",9),),
                 audience=("self","north"))
        self.add("prepared",10,Support(READY,10,needs=(SAME,SECOND,PROMISE)))
        require(self.status(FIRST,2)=="supported" and self.status(SECOND,2)=="unknown"
                and self.status(FIRST)=="unknown" and self.status(SECOND)=="supported"
                and self.status(FIRST,15,"south")=="supported"
                and self.status(SECOND,15,"north")=="supported","wrong time or audience")
        require(self.status(SAME,8,"north")=="unknown" and self.status(PROMISE)=="supported"
                and self.status(COMPLETED)=="opposed","identity or obligation leaked")
        self.add("permission",11,Support(AVAILABLE,11))
        prior = self.agent("status")
        answer = self.agent("imagine",record("unavailable",12,Support(AVAILABLE.opposite(),12),
                                            kind="assumption"),asdict(AVAILABLE),15,"self",1024)
        require(answer["answer"]["status"]=="conflict" and self.agent("status")==prior,
                "hypothetical changed evidence")
        for item,code in self.files.probe():
            self.add("receipt-"+item,13,Support(Atom("returned",(item,str(code))),13),kind="receipt")
        self.add("access-cut",14,cuts=(Cut("permission",13),),kind="observation")
        require(self.status(AVAILABLE)=="unknown" and self.status(AVAILABLE,12)=="supported",
                "actual permission evidence did not retire")
        self.results.update(errors=[n for _,n in self.files.calls],prior_version=self.then)

    def command(self,action,handle):
        self.dependencies = [condition(attached(handle))] if handle is not None else []
        self.action = action
        plan = self.agent("predict",[action],.12,[],self.dependencies)
        self.ticket = plan["ticket"]
        self.agent("release",self.ticket,0)

    def observed(self,raw,elapsed):
        self.steps.append((self.action,self.dependencies,raw,elapsed))
        self.agent("receipt",self.ticket,self.action,raw,elapsed)

    def options(self,candidates):
        self.candidates = candidates
        self.before = self.identify()
        self.before_state = self.agent("status")
        self.prior = self.offer(self.before)

    def offer(self,label):
        return self.agent("predict",self.candidates,.12,[condition(READY,15),condition(attached(label))],[])

    def target(self,raw):
        self.goal = raw
        self.intended = self.agent("goal",self.prior["ticket"],raw,None)
        return "check"

    def clean(self,label):
        # Counterfactual computation for grading only. Same physical history, corrected from outset.
        check = Session(self.net,self.revision)
        check(["begin",self.start])
        check(["evidence",record("initial",1,Support(attached(label),1))])
        for action,dependencies,raw,elapsed in self.steps:
            plan = check(["predict",[action],.12,[],dependencies])
            check(["release",plan["ticket"],0])
            check(["receipt",plan["ticket"],action,raw,elapsed])
        return check.status()["state"]

    def inspection(self,observed):
        require(observed in self.handles,"unbound inspection")
        other, = [h for h in self.handles if h!=observed]
        self.add("device",16,Support(attached(observed),1),Support(attached(other).opposite(),1),
                 kind="receipt",content=observed,audience=("self","north"))
        conflict = self.status(attached(self.before),5)
        require(conflict==("conflict" if observed!=self.before else "supported"),"wrong support mode")
        self.add("label-correction",17,cuts=(Cut("label"),),audience=("self","north"))
        after = self.identify()
        revised = self.agent("status")
        require(revised["ticket"] is None and self.identify("south")==self.before
                and self.identify("north")==observed and self.identify(known=self.then)==self.before
                and after==observed,"plan or identity update failed")
        require(self.agent("occurrence","signout","self",None)["content"]==self.files.note.read_text()
                ==self.before,"incorrect action erased")
        require(self.status(READY)=="supported","unrelated support lost")
        current = self.offer(after)
        decision = self.agent("goal",current["ticket"],self.goal,None)
        pick = decision["selected"]
        receipt = self.agent("release",current["ticket"],pick)
        self.action = receipt["motor"]
        self.ticket = current["ticket"]
        self.results.update(initial=self.intended["selected"],chosen=pick,corrected=after!=self.before,
                            forecast_change=self.prior["forecasts"]!=current["forecasts"],
                            restored_exactly=revised["state"]==self.clean(observed),
                            state_change=revised["state"]!=self.before_state["state"],
                            rebuilt=revised["rebuilt"],prior=self.intended["scores"],new=decision["scores"],
                            credited=revised["received"],replay_bytes=revised["replay_bytes"])
        return pick

    def executed(self,raw,elapsed):
        if self.agent.trail:
            # The device has acted. Hold the receipt outside the worker through the restart.
            self.trace = self.agent.restore()
        out = self.agent("receipt",self.ticket,self.action,raw,elapsed)
        require(out["received"]==6 and out["release"] is None,"incorrect effect accounting")
        self.results.update(received=out["received"],trace=self.trace,final_version=out["version"])


def grade(answers,records):
    require(len(answers["rows"])==len(records),"incomplete group")
    fields = []
    for a,r in zip(answers["rows"],records):
        require(a["changed"]==r["corrected"] and r["chosen"]==a["settled"],"different intervention")
        fields.append(dict(corrected=r["corrected"],prior=r["initial"]==a["index"],
                           chosen=r["chosen"]==a["index"],changed=r["chosen"]!=r["initial"],
                           close=a["to_goal"]<a["to_other"] and a["to_goal"]<=.4,
                           exact=r["restored_exactly"],state_changed=r["state_change"],
                           predicted=r["forecast_change"],stable=a["setup"]<=.4 and a["spread"]>=1))
    grouped = {}
    for name,amend in (("amend",True),("confirm",False)):
        hits = [row for row in fields if row["corrected"]==amend]
        grouped[name] = dict(n=len(hits),**{key:sum(x[key] for x in hits) for key in fields[0]})
    return grouped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records",type=Path)
    parser.add_argument("weights",type=Path)
    parser.add_argument("--trail",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,meta = world_fit.load(args.weights)
    cases = []
    current = None
    actions = {"begin","command","observed","options","target","inspection","executed"}
    try:
        for line in sys.stdin:
            require(len(line)<=70000,"oversized observation")
            kind,*data = json.loads(line)
            if kind=="done":
                require(current is None and cases,"incomplete trial")
                break
            require(kind in actions,"unknown input")
            if kind=="begin":
                require(current is None,"concurrent episodes")
                current = Episode(args.weights,net,meta["digest"],args.trail if not cases else None)
            result = getattr(current,kind)(*data)
            if result is not None:
                print(result,flush=True)
            if kind=="executed":
                cases.append(current.results)
                current.close()
                current = None
        else:
            raise EOFError("no end marker")
    finally:
        if current is not None:
            current.close()
    with args.records.open("x") as out:
        out.write(encode(dict(models=dict(actor=meta["digest"]),records=cases)))


if __name__=="__main__":
    main()
