"""A bounded integration exercise in the shared predictive loop.

The original control supplies structured reports. The reader variant receives
a text, a question and an opportunity to inspect an independent document.
Device direction is never part of a proposition or an input in either case.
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
from .__main__ import Session,adapter
from .basis import Atom,Record,Support,Cut
from .interpretation import Scope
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
    def __init__(self,path,model,revision,home=None,reader=None,reader_path=None):
        self.path = path
        self.reader_path = reader_path
        self.trail = Trajectory(home) if home else None
        self.process = None
        self.local = None
        if self.trail:
            self.launch()
        else:
            self.local = Session(model,revision,reader=reader)

    def launch(self):
        flags = ["--reader",str(self.reader_path)] if self.reader_path else []
        self.process = subprocess.Popen([sys.executable,"-B","-m","n01",str(self.path),*flags],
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
    def __init__(self,path,net,revision,home,reader=None,reader_path=None):
        self.net = net
        self.revision = revision
        self.agent = Client(path,net,revision,home,reader,reader_path)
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


class Dialogue(Episode):
    """The examiner supplies the question, two registered histories and the goal.

    The actor decides whether to request the register before a real operation.
    No correct device identity enters this worker unless it pays for a check.
    """
    def begin(self,raw,handles,claim):
        super().begin(raw,handles,claim)
        scope = Scope(tuple(handles),tuple(map(attached,handles)),5,(.5,.5))
        self.add("roster",15,kind="observation",content=scope.encode())

    def target(self,raw):
        super().target(raw)
        return "notice"

    def notice(self,text,question,price):
        # An explicit administrative withdrawal says the handover is unreliable.
        # It gives neither the correct device nor an assertion that it changed.
        self.add("old-list-void",16,kind="receipt",cuts=(Cut("label"),),audience=("self","north"))
        initial = self.agent("status")
        require(initial["ticket"] is None and self.identify() is None,"old guess still active")
        self.add("message",17,kind="report",content=text)
        reading = self.agent("interpret","meaning",18,"message","roster",question)["reading"]
        require(self.identify() is None and self.agent("status")["state"]==initial["state"],
                "text was silently promoted to physical truth")
        proposal = self.agent("predict",self.candidates,.12,[condition(READY,15)],[],"meaning")
        self.ticket = proposal["ticket"]
        advice = self.agent("investigate",self.ticket,self.goal,price,1.)
        require(self.agent("status")["state"]==initial["state"],"imagination altered the real state")
        self.results.update(initial=self.intended["selected"],advice=advice,
                            scores=reading["scores"],question=reading["key"],reader=reading["model"],
                            forecast_change=proposal["forecasts"]!=self.prior["forecasts"],
                            first_state_changed=initial["state"]!=self.before_state["state"])
        if advice["inspect"]:
            return "inspect"
        return self.act(advice["selected"])

    def inspection(self,observed):
        require(self.results["advice"]["inspect"] and observed in self.handles,"unrequested inspection")
        other, = (key for key in self.handles if key!=observed)
        self.add("device",19,Support(attached(observed),1),Support(attached(other).opposite(),1),
                 kind="receipt",content=observed,audience=("self","north"))
        revised = self.agent("status")
        require(revised["ticket"] is None and self.identify()==observed and self.identify("north")==observed,
                "confirmation failed to invalidate tentative forecast")
        current = self.offer(observed)
        self.ticket = current["ticket"]
        decision = self.agent("goal",self.ticket,self.goal,None)
        prior = self.results["advice"]["conditional"][self.handles.index(observed)]
        require(decision["scores"]==prior,"hypothetical and confirmed predictions diverged")
        self.results.update(exact=revised["state"]==self.clean(observed),confirmed=decision["scores"])
        return self.act(decision["selected"])

    def act(self,index):
        require(self.identify("south")==self.before and self.identify(known=self.then)==self.before,
                "earlier knowledge or another viewpoint was overwritten")
        require(self.agent("occurrence","signout","self",None)["content"]==self.files.note.read_text()
                ==self.before,"earlier physical record lost")
        sent = self.agent("release",self.ticket,index)
        self.action = sent["motor"]
        self.results.update(chosen=index,rebuilt=self.agent("status")["rebuilt"])
        return index


def grade_dialogue(answers,records):
    """Only the scorer sees the hidden setting and unchosen options after the run."""
    require(len(answers["rows"])==len(records),"incomplete assessment")
    fields = []
    for a,r in zip(answers["rows"],records):
        prior = r["advice"]
        paid = a["queried"]
        require(r["chosen"]==a["settled"] and paid==prior["inspect"] and prior["cost"]==a["price"],
                "inconsistent delivery")
        pick = lambda values:max(range(len(values)),key=values.__getitem__)
        checked = pick(prior["conditional"][a["identity"]])
        before = prior["selected"]
        require(r["chosen"]==(checked if paid else before),"decision not implemented")
        require(not paid or r["exact"],"confirmed history failed to rebuild")
        right = a["index"]
        after = r["chosen"]==right
        close = a["to_goal"]<a["to_other"] and a["to_goal"]<=.4
        stable = a["setup"]<=.4 and a["spread"]>=1
        text = pick(r["scores"])
        fields.append(dict(known=not a["unknown"],same=a["same"],stable=stable,paid=paid,
                           read=text==(2 if a["unknown"] else a["identity"]),rejected=text==2,
                           choose=after,actual=close,old=r["initial"]==right,skip=before==right,
                           check=checked==right,changed=checked!=before,corrected=paid and before!=right and after,
                           harmed=paid and before==right and not after,
                           net=float(after)-a["price"]*paid,net_check=float(checked==right)-a["price"],
                           desired=prior["gain"],actual_value=paid*(int(after)-int(before==right)),
                           would_pay=prior["gain"]>.10,expensive=a["price"]>.5))
    def total(items):
        return dict(n=len(items),**{k:round(sum(row[k] for row in items),7) for k in fields[0]})
    out = dict(all=total(fields))
    for key in ("known","same","stable","paid","expensive"):
        out[key] = total([r for r in fields if r[key]])
        out["not_"+key] = total([r for r in fields if not r[key]])
    return out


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
    parser.add_argument("--reader",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,meta = world_fit.load(args.weights)
    reader = adapter(args.reader) if args.reader else None
    cases = []
    current = None
    actions = {"begin","command","observed","options","target","inspection","executed"}
    if reader:
        actions.add("notice")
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
                cls = Dialogue if reader else Episode
                current = cls(args.weights,net,meta["digest"],args.trail if not cases else None,reader,args.reader)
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
        models = dict(actor=meta["digest"])
        if reader:
            models["reader"] = reader.revision
        out.write(encode(dict(models=models,records=cases)))


if __name__=="__main__":
    main()
