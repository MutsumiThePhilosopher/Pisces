"""Paired adverse-evidence selection and prospective cross-software episodes."""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import h05_single_class_protocol as prior_trial
import h05_adverse_native as native
from h05_state_interference_protocol import cli,prior
from ps06_particle_belief import digest

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Adverse-Feedback-v1.json"
LAST=ROOT/"results/h05-open-learning-single-class-feedback-v1"
NEURAL={"pair":"pair","positive":"positive","signed":"signed","adverse":"signed","random":"signed",
        "continual":"signed","zero":"signed","swap":"signed","frozen":"signed","floor":"signed"}
SIMPLE={"token":"recent-token","token-zero":"recent-token","token-swap":"recent-token",
        "description":"recent-description","linear":"linear","literal":"literal","lexical":"lexical"}
ARMS=(*NEURAL,*SIMPLE,"fixed")
LIVE=tuple(a for a in ARMS if a not in ("fixed","lexical","frozen","floor"))
SOURCE=("pair","continual","token","description","linear","literal")
FILTERED=("adverse","random","continual","zero","swap")
PANELS=("cold","matched","matched-revision","matched-retention","autonomous","revision","retention")
SOURCE_PHASE=("source-0","source-1")
SHARED_PHASE=("shared","shared-revision")


def config():
    return json.loads(REG.read_text())


def signature():
    pinned=json.loads((LAST/"stable-signature.json").read_text())
    evidence={n:digest(LAST/n) for n in ("freeze.json","verified.json")}
    if any(pinned[n]!=h for n,h in evidence.items()):
        raise ValueError("previous signed/positive result changed")
    files=tuple(ROOT/n for n in ("h05_adverse_native.py","h05_adverse_protocol.py","h05_adverse_run.py",
                                  "verify_h05_adverse.py"))+(REG,)
    return dict(previous=evidence,inherited=prior_trial.signature(),identity=native.identity(),
                options={s:list(x) for s,x in native.OPTIONS.items()},
                files={f.relative_to(ROOT.parents[1]).as_posix():digest(f) for f in files})


@dataclass(frozen=True)
class Event:
    panel:str
    stage:str
    index:int
    arm:str
    fixture:native.Case


def schedule(seed,root,cfg):
    c=root%2
    for context in (0,1):
        for i in range(cfg["source_visits"]):
            yield Event("element",f"source-{context}",i,"fixed",native.case(seed,"element",root,10+i,context,0))
    for panel in native.SURFACES:
        for arm in ARMS:
            yield Event(panel,"cold",0,arm,native.case(seed,panel,root,45,c,1))
        for stage,num,contract in (("shared",50,c),("shared-revision",70,1-c)):
            for i in range(cfg["shared_visits"]):
                yield Event(panel,stage,i,"fixed",native.case(seed,panel,root,num+i,contract,0))
            measured="matched" if stage=="shared" else "matched-revision"
            for arm in ARMS:
                yield Event(panel,measured,0,arm,native.case(seed,panel,root,num+10,contract,1))
        for arm in ARMS:
            yield Event(panel,"matched-retention",0,arm,native.case(seed,"element",root,110,c,2))
        for phase,num,contract in (("autonomous",130,c),("revision",150,1-c)):
            for i in range(cfg["autonomous_visits"]):
                chosen=native.case(seed,panel,root,num+i,contract,0)
                for arm in ARMS:
                    yield Event(panel,phase+"-practice",i,arm,chosen)
            for arm in ARMS:
                yield Event(panel,phase,0,arm,native.case(seed,panel,root,num+10,contract,2))
        for arm in ARMS:
            yield Event(panel,"retention",0,arm,native.case(seed,"element",root,110,c,2))


def identity(event,root):
    return dict(root=root,panel=event.panel,stage=event.stage,episode=event.index,arm=event.arm)


def presented(seed,root,fixture):
    return np.random.default_rng(cli.token_hash(f"{seed}/{root}/{fixture.token}/labels")).permutation(6).tolist()


def fixed_order(root,event,presentation):
    choice=(root+event.index)%6
    return [presentation.index((choice+i)%6) for i in range(6)]


def query(event,presentation,previous):
    story=event.fixture.prompt
    if previous is not None:
        result=previous["result"]
        doc=native.OPTIONS[event.fixture.surface][result["action"]]
        output=result["observation"] or ("Native error." if result["status"] else "No output.")
        story+=f" Latest operation: {doc} Result: {output.replace(chr(10),' ')}"
    item=dict(app=event.fixture.surface,prompt=story[:380])
    options=[[f"choice-{i}",native.OPTIONS[event.fixture.surface][n]] for i,n in enumerate(presentation)]
    packet=cli.positions(item,{item["app"]:{"options":options}})[1]
    allowed=[i for i in range(6) if previous is None or i!=previous["position"]]
    return item,options,packet,allowed


def grade_move(before,after,result):
    if result["status"]:
        return "native_error"
    if after[:2]>before[:2]:
        return "improved"
    if after[:2]<before[:2]:
        return "harmful"
    return "neutral_read" if result["operation"]=="observe" else "neutral_write"


def indices(arm,rows,seed,root,event):
    all_rows=list(range(len(rows)))
    if arm not in FILTERED or any(r[-1]=="improved" for r in rows):
        return all_rows
    adverse=[i for i,r in enumerate(rows) if r[-1] in ("harmful","native_error")]
    if arm!="random":
        return adverse
    key=cli.token_hash(f"{seed}/{root}/{event.fixture.token}/{event.stage}/equal_j")
    rng=np.random.default_rng(key)
    return sorted(int(i) for i in rng.choice(len(rows),size=len(adverse),replace=False))


def pack(rows,chosen):
    if not chosen:
        return np.zeros(prior_trial.parent.SLOTS*(prior_trial.parent.FEATURES+2),np.float32)
    return prior_trial.input_slate([(*rows[i][:-1],rows[i][-1]=="improved") for i in chosen])


class Histories:
    def __init__(self,root,empty):
        self.root,self.empty=root,empty
        self.sources={i:{a:self.new(a) for a in SOURCE} for i in (0,1)}
        self.branches={}

    def new(self,arm):
        if arm in NEURAL:
            return self.empty
        return prior_trial.parent.simple_policy(SIMPLE[arm]) if arm in SIMPLE else None

    def states(self,event):
        stage=event.stage
        if stage in SOURCE_PHASE:
            return self.sources[int(stage[-1])]
        group=("matched" if stage in ("shared","matched","shared-revision","matched-revision","matched-retention")
               else "cold" if stage=="cold" else "closed-loop")
        key=event.panel,group
        if key not in self.branches:
            correct,swapped=self.sources[self.root%2],self.sources[1-self.root%2]
            s={a:self.new(a) for a in ARMS}
            s.update({a:correct["pair"] for a in ("pair","positive","signed","adverse","random","frozen")})
            s.update(continual=correct["continual"],swap=swapped["continual"])
            s.update({a:deepcopy(correct[a]) for a in ("token","description","linear","literal")})
            s["token-swap"]=deepcopy(swapped["token"])
            self.branches[key]=s
        return self.branches[key]


def sinks(event):
    if event.stage in SOURCE_PHASE:
        return SOURCE
    if event.stage in SHARED_PHASE:
        return LIVE
    if event.stage.endswith("-practice") and event.arm in LIVE:
        return (event.arm,)
    return ()
