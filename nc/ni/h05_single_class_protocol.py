"""Paired, prospective clean-credit schedules and bounded learner bindings."""
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import h05_stateful_protocol as parent
import h05_single_class_native as native
from h05_state_interference_protocol import cli, prior
from ps06_particle_belief import digest

ROOT = Path(__file__).resolve().parent
REG = ROOT/"PREREG/H05-Open-Learning-Single-Class-Feedback-v1.json"
LAST = ROOT/"results/h05-open-learning-stateful-native-v1"
NEURAL = {"pair":"pair","positive":"positive","signed":"signed","continual":"positive",
          "positive-zero":"positive","positive-swap":"positive","frozen":"positive"}
BASELINES = {"token":"recent-token","token-zero":"recent-token","token-swap":"recent-token",
             "description":"recent-description","description-zero":"recent-description",
             "description-swap":"recent-description","literal":"literal","linear":"linear","lexical":"lexical"}
ARMS = (*NEURAL,*BASELINES,"fixed")
LIVE = tuple(a for a in ARMS if a not in ("frozen","fixed","lexical"))
SOURCE = ("pair","continual","token","description","literal","linear")
CONDITIONS = ("initial","clean","matched","autonomous","revision","retention")


def config():
    return json.loads(REG.read_text())


def signature():
    prior_stable=json.loads((LAST/"stable-signature.json").read_text())
    previous={n:digest(LAST/n) for n in ("freeze.json","verified.json")}
    if any(prior_stable[n]!=h for n,h in previous.items()):
        raise ValueError("inherited stateful report changed")
    paths=(REG,*(ROOT/n for n in ("h05_single_class_core.py","h05_single_class_worker.py","h05_single_class_stream.py",
            "h05_single_class_native.py","h05_single_class_protocol.py","h05_single_class_run.py","verify_h05_single_class.py")))
    return dict(previous=previous,inherited=parent.signature(),identities=native.identity(),
                catalogues={s:[list(o) for o in opts] for s,opts in native.OPTIONS.items()},
                files={f.relative_to(ROOT.parents[1]).as_posix():digest(f) for f in paths})


@dataclass(frozen=True)
class Event:
    panel: str
    stage: str
    index: int
    arm: str
    case: native.Fixture


def schedule(seed,root,cfg):
    setting=root%2
    for c in (0,1):
        for i in range(cfg["source_visits"]):
            yield Event("config",f"source-{c}",i,"fixed",native.fixture(seed,"config",root,10+i,c,0))
    for panel in native.SURFACES:
        for i in range(cfg["shared_visits"]):
            yield Event(panel,"shared",i,"fixed",native.fixture(seed,panel,root,30+i,setting,0))
        for stage,stamp in (("initial",51),("clean",51),("matched",51)):
            case=native.fixture(seed,panel,root,stamp,setting,1)
            for a in ARMS:
                yield Event(panel,stage,0,a,case)
        for stage,stamp,c in (("autonomous",70,setting),("revision",100,1-setting)):
            for i in range(cfg["autonomous_visits"]):
                case=native.fixture(seed,panel,root,stamp+i,c,0)
                for a in ARMS:
                    yield Event(panel,stage+"-practice",i,a,case)
            case=native.fixture(seed,panel,root,stamp+10,c,2)
            for a in ARMS:
                yield Event(panel,stage,0,a,case)
        rc=native.fixture(seed,"config",root,140,setting,2)
        for a in ARMS:
            yield Event(panel,"retention",0,a,rc)


def ordering(seed,root,case):
    key=cli.token_hash(f"{seed}/{root}/{case.token}/display/v1")
    return np.random.default_rng(key).permutation(6).tolist()


def fixed(root,event,presentation):
    # Balance first primitive over practice visits without looking up outcomes.
    first=(root+event.index)%6
    return [presentation.index((first+i)%6) for i in range(6)]


def query(event,presentation,recent):
    prompt=event.case.prompt
    if recent is not None:
        result=recent["result"]
        exposed=native.OPTIONS[event.case.surface][result["action"]][1]
        observation=result["observation"] or ("Native error." if result["status"] else "No visible output.")
        prompt+=f" Latest operation: {exposed} Result: {observation}"
    item={"app":event.case.surface,"prompt":prompt[:380]}
    options=[[f"choice-{i}",native.OPTIONS[event.case.surface][a][1]] for i,a in enumerate(presentation)]
    packet=cli.positions(item,{event.case.surface:{"options":options}})[1]
    allowed=[i for i in range(len(options)) if recent is None or recent["position"]!=i]
    return item,options,packet,allowed


class Histories:
    """Arms store a single checkpoint per environment/feedback branch."""
    def __init__(self,root,zero):
        self.root,self.zero=root,zero
        self.sources={i:{a:self.fresh(a) for a in SOURCE} for i in (0,1)}
        self.states={}
        self.clean_seen=set()

    def fresh(self,a):
        if a in NEURAL:
            return self.zero
        return parent.simple_policy(BASELINES[a]) if a in BASELINES else None

    def branch(self,panel,branch):
        key=panel,branch
        if key not in self.states:
            correct,other=self.sources[self.root%2],self.sources[1-self.root%2]
            group={a:self.fresh(a) for a in ARMS}
            for a in ("pair","positive","signed","frozen"):
                group[a]=correct["pair"]
            group.update(continual=correct["continual"], **{"positive-swap":other["pair"]})
            for a in ("token","description","literal","linear"):
                group[a]=deepcopy(correct[a])
            for a in ("token","description"):
                group[a+"-swap"]=deepcopy(other[a])
            self.states[key]=group
        return self.states[key]

    def for_policy(self,event):
        if event.stage.startswith("source-"):
            return self.sources[int(event.stage[-1])]
        phase=event.stage
        if phase in ("shared","matched"):
            return self.branch(event.panel,"matched")
        if phase in ("initial","clean"):
            return self.branch(event.panel,phase)
        return self.branch(event.panel,"online")

    def destinations(self,event,clean):
        if event.stage.startswith("source-"):
            return {"source":(self.for_policy(event),SOURCE)}
        if event.stage=="shared":
            output={"matched":(self.for_policy(event),LIVE)}
            if clean and event.panel not in self.clean_seen:
                self.clean_seen.add(event.panel)
                output["only-clean"]=(self.branch(event.panel,"clean"),LIVE)
            return output
        if event.stage.endswith("-practice") and event.arm in LIVE:
            return {"online":(self.for_policy(event),(event.arm,))}
        return {}


def input_slate(evidence):
    return parent.update_slate(evidence)
