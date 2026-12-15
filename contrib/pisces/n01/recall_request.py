"""Follow an instruction referring to a past contact, without a target image."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

from . import cooperation as lab,decision,world_fit
from .__main__ import adapter
from .basis import Cut,Support
from .cooperation import require,attached,condition
from .joint_trace import encode


class Visit(lab.Dialogue):
    def begin(self,raw,handles,claim):
        super().begin(raw,handles,claim)
        del self.start
        self.labels = []
        self.visible = sha256()
        self.update(raw,handles,claim)

    def update(self,*values):
        self.visible.update(encode(values).encode())

    def command(self,action):
        self.update(action)
        super().command(action,None)

    def observed(self,raw,elapsed,tag):
        self.update(raw,tag)
        out = self.agent("receipt",self.ticket,self.action,raw,elapsed)
        require(out["replay_bytes"]==0,"unexpected private archive in the agent")
        if tag is not None:
            require(tag in self.handles,"not an observed label")
            key = "annotation-"+str(len(self.labels))
            text = encode(dict(receipt="physical:"+self.ticket,subject=tag))
            self.add(key,15,kind="observation",content=text)
            self.labels.append(key)

    def project(self,source=None,price=0.):
        prior = self.agent("predict",self.candidates,.12,[condition(lab.READY,15)],[])
        self.ticket = prior["ticket"]
        decision = self.agent("locate",self.ticket,"roster",self.labels,source,price,1.)
        require(decision["selected"] is not None,"unavailable goals")
        return prior["forecasts"],decision

    def options(self,candidates):
        self.update(candidates)
        self.candidates = candidates
        require(len(self.labels)==len(self.handles)==2,"both earlier visits are required")
        self.before = self.identify()
        self.before_state = self.agent("status")
        self.before_signal,self.old = self.project()
        require(self.old["status"]=="confirmed","could not seal the first interpretation")
        return "notice"

    def notice(self,text,question,price):
        self.update(text)
        self.add("old-list-void",16,kind="receipt",cuts=(Cut("label"),),audience=("self","north"))
        require(self.agent("status")["ticket"] is None and self.identify() is None,
                "the old intention was not retired")
        self.add("message",17,kind="report",content=text)
        reading = self.agent("interpret","meaning",18,"message","roster",question)["reading"]
        seal,advice = self.project("meaning",price)
        state = self.agent("status")
        require(advice["status"]=="tentative" and self.identify() is None,"interpretation became evidence")
        require(state["state"]==self.before_state["state"] and seal==self.before_signal and
                self.old["conditional"]==advice["conditional"],"a new question changed the physical future")
        self.results.update(visual=self.visible.hexdigest(),sealed=seal,advice=advice,
                            scores=reading["scores"],question=reading["key"],reader=reading["model"],
                            initial=self.old["selected"],storage=state["storage"],
                            active=state["received"],retained=state["replay_bytes"])
        return "inspect" if advice["inspect"] else self.act(advice["selected"])

    def inspection(self,observed):
        require(self.results["advice"]["inspect"] and observed in self.handles,"unrequested inspection")
        other, = (key for key in self.handles if key!=observed)
        self.add("device",19,Support(attached(observed),1),Support(attached(other).opposite(),1),
                 kind="receipt",content=observed,audience=("self","north"))
        require(self.agent("status")["ticket"] is None and self.identify()==observed,
                "confirmed goal did not replace the proposal")
        seal,informed = self.project()
        require(seal==self.before_signal and informed["status"]=="confirmed"
                and informed["conditional"]==self.old["conditional"],"a check rewrote the forecasts")
        return self.act(informed["selected"])

    def executed(self,raw,elapsed):
        trace = self.agent.restore() if self.agent.trail else None
        out = self.agent("receipt",self.ticket,self.action,raw,elapsed)
        require(out["received"]==len(self.candidates)+2 and out["replay_bytes"]==0,
                "incorrect receipt or undeclared storage")
        self.results.update(trace=trace,received=out["received"],realized=out["score"])


def preferred(row):
    return max(range(len(row)),key=row.__getitem__)


def grade(answers,records):
    require(len(records)==len(answers["rows"])>0 and len(records)%2==0,"unfinished paired trials")
    observations = []
    for i,(case,r) in enumerate(zip(answers["rows"],records,strict=True)):
        require(case["choice"]==r["chosen"] and case["paid"]==r["advice"]["inspect"]
                and case["pair"]==i//2,"mismatched observation")
        expected = case["index"]
        query = r["advice"]
        correct = case["identity"]
        values = query["conditional"]
        informed = preferred(values[correct])
        raw = preferred(query["mass"][correct])
        require(r["chosen"]==(informed if case["paid"] else query["selected"]),"wrong branch")
        paid = case["paid"]
        no_words = decision.inspect("review",values,(.5,.5),case["cost"],1.,None,[])
        neutral = informed if no_words["inspect"] else no_words["selected"]
        observed = case["touched"]<=.2
        measures = dict(actual=observed,paid=paid,net=float(observed)-case["cost"]*paid,
                        reading=preferred(r["scores"])==(2 if case["unknown"] else correct),
                        initial=r["initial"]==expected,skip=query["selected"]==expected,
                        chosen=r["chosen"]==expected,informed=informed==expected,mass=raw==expected,
                        neutral=neutral==expected,neutral_paid=no_words["inspect"],
                        neutral_net=float(neutral==expected)-case["cost"]*no_words["inspect"],
                        changed=r["initial"]!=r["chosen"],judgments_differ=preferred(values[0])!=preferred(values[1]))
        observations.append((case,measures))
    def report(when):
        selected = [v for c,v in observations if when(c)]
        return dict(n=len(selected),**{k:round(sum(v[k] for v in selected),6) for k in observations[0][1]})
    pairs = []
    for i in range(0,len(records),2):
        a,b = answers["rows"][i:i+2]
        x,y = records[i:i+2]
        if not a["unknown"]:
            require(a["identity"]!=b["identity"],"expected different questions")
            good = (x["visual"]==y["visual"] and a["verified"] and b["verified"] and
                    a["audit"]["mapping"]==b["audit"]["mapping"])
            pairs.append((good,x["chosen"]!=y["chosen"],a["touched"]<=.2 and b["touched"]<=.2))
    return dict(all=report(lambda c:True),verified=report(lambda c:c["verified"]),
                moved=report(lambda c:c["verified"] and c["change"]),
                stayed=report(lambda c:c["verified"] and not c["change"]),
                known=report(lambda c:not c["unknown"]),missing=report(lambda c:c["unknown"]),
                paired=dict(n=len(pairs),identical=sum(t[0] for t in pairs),
                            changed=sum(t[1] for t in pairs if t[0]),both=sum(t[2] for t in pairs if t[0])),
                prices=[report(lambda c:c["cost"]==v) for v in (.1,.3,.55)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("weights",type=Path)
    parser.add_argument("reader",type=Path)
    parser.add_argument("--trail",type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net,meta = world_fit.load(args.weights)
    reader = adapter(args.reader)
    cases = []
    current = None
    try:
        for line in sys.stdin:
            require(len(line)<70000,"oversized input")
            kind,*params = json.loads(line)
            if kind=="done":
                require(current is None and cases,"unfinished experiment")
                break
            require(kind in ("begin","command","observed","options","notice","inspection","executed"),
                    "unexpected event or old image as a goal")
            if kind=="begin":
                require(current is None,"two active episodes")
                current = Visit(args.weights,net,meta["digest"],args.trail if not cases else None,reader,args.reader)
            value = getattr(current,kind)(*params)
            if value is not None:
                print(value,flush=True)
            if kind=="executed":
                cases.append(current.results)
                current.close()
                current = None
        else:
            raise EOFError("end marker missing")
    finally:
        if current is not None:
            current.close()
    with args.out.open("x") as out:
        out.write(encode(dict(models=dict(actor=meta["digest"],reader=reader.revision),records=cases)))


if __name__=="__main__":
    main()
