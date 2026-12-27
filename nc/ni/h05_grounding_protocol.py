"""Frozen action-language interventions with an independent native cue channel."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import h05_grounding_native as native
import h05_paired_protocol as previous
from h05_paired_protocol import cli,prior
from ps06_particle_belief import digest

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Action-Grounding-v1.json"
LAST=ROOT/"results/h05-open-learning-paired-observation-v1"
LEARNERS=("grounded","permuted","empty-action","wrong-history")
BASELINES=("token","linear","literal","lexical")
HELD=("frozen","grounded","permuted","empty-action","wrong-history","peer","role-schema",
      "familiar-cue","masked-cue",*BASELINES)
RETENTION=("frozen","grounded","permuted","wrong-history","self-learned")
AUTO=("free-grounded","grounded-probe","frozen-probe","self-learned","self-probe","token-probe","fixed-retry")


def config():
    return json.loads(REG.read_text())


def signature():
    expected=json.loads((LAST/"stable-signature.json").read_text())
    evidence={n:digest(LAST/n) for n in ("freeze.json","verified.json","origins.jsonl.gz")}
    if any(expected[n]!=v for n,v in evidence.items()):
        raise ValueError("previous numerical lineage was modified")
    paths=tuple(ROOT/n for n in ("h05_grounding_native.py","h05_grounding_protocol.py",
                                  "h05_grounding_run.py","verify_h05_grounding.py"))+(REG,)
    return dict(prior=previous.signature(),history=evidence,identities=native.identity(),
                descriptions={s:[list(rows) for rows in v] for s,v in native.TEXT.items()},
                files={f.relative_to(ROOT.parents[1]).as_posix():digest(f) for f in paths})


@dataclass(frozen=True)
class Event:
    root:int
    panel:str
    stage:str
    arm:str
    style:int
    fixture:object


def cues(seed,root,cfg):
    for surface in native.SURFACES:
        for i in range(cfg["pairs_per_orientation"]):
            yield surface,i,tuple(native.fixture(seed,root,surface,10+i,b,0) for b in (False,True))


def practice(seed,root,cfg):
    for surface in native.SURFACES:
        for i in range(cfg["matched_per_orientation"]):
            for side in (False,True):
                f=native.fixture(seed,root,surface,30+i,side,0)
                yield Event(root,surface,"matched-practice","matched",i%2,f)


def schedule(seed,root,cfg,historical):
    for surface in native.SURFACES:
        for i in range(cfg["self_per_orientation"]):
            for side in (False,True):
                f=native.fixture(seed,root,surface,50+i,side,0)
                yield Event(root,surface,"self-practice","self-learned",i%2,f)
        for side in (False,True):
            fresh=native.fixture(seed,root,surface,70,side,1+root%2)
            for stage,style in (("familiar",root%2),("heldout",2),("disjoint",3)):
                available=HELD if stage=="heldout" else ("frozen","grounded","permuted","role-schema","token","linear")
                for a in available:
                    yield Event(root,surface,stage,a,style,fresh)
            for a in AUTO:
                yield Event(root,surface,"autonomy",a,2,fresh)
            prior_fixture=previous.native.source.Fixture(**historical[root,side]["fixture"])
            for a in RETENTION:
                yield Event(root,surface,"retention",a,0,prior_fixture)


def event_id(e):
    return dict(root=e.root,panel=e.panel,stage=e.stage,arm=e.arm,style=e.style,enabled=e.fixture.enabled)


def positions(seed,e):
    key=cli.token_hash(f"{seed}/{e.root}/{e.fixture.token}/grounding-actions")
    return np.random.default_rng(key).permutation(len(native.TEXT[e.panel][0])).tolist()


def cards(e,position):
    if e.fixture.surface=="element":
        return previous.cards(e.fixture,position)
    if e.arm=="role-schema":
        vocab=previous.native.source.OPTIONS["element"]+("Read the alternative description.",)
    else:
        vocab=native.TEXT[e.panel][e.style]
    return [[f"choice-{i}",vocab[a]] for i,a in enumerate(position)]


def base_packet(fixture,cards,cue):
    return previous.encode(fixture,cards,cue)


def write_packet(fixture,cards,cue,items):
    return previous.previous.feedback_packet(fixture,cards,cue,"prototype",items)


def crossed(seed,e,receipts):
    # Use exactly the same measured outcomes. Rotate only which attempted action owns each receipt.
    index=1+int(cli.token_hash(f"{seed}/{e.root}/{e.fixture.token}/permutation")%2)
    return [dict(position=r["position"],success=receipts[(j+index)%len(receipts)]["success"])
            for j,r in enumerate(receipts)]


class TokenMemory:
    """Fixed 1 KiB of observed cue correspondences and contextual action effects."""
    def __init__(self):
        self.bindings=np.zeros((16,2),np.float32)
        self.events=np.zeros((2,56,2),np.float32)

    def link(self,anchor,raw):
        self.bindings[cli.token_hash(raw)%16,int(anchor=="on")]+=1

    def context(self,raw):
        n=self.bindings[cli.token_hash(raw)%16]
        if raw in ("on","off"):
            return int(raw=="on")
        return int(np.argmax(n)) if n.sum() else None

    @staticmethod
    def slots(doc):
        return sorted({cli.token_hash(t)%56 for t in cli.tokens(doc)})

    def feed(self,cue,opts,items):
        lane=self.context(cue)
        if lane is None:
            return
        for v in items:
            self.events*=.96
            self.events[lane,self.slots(opts[v["position"]][1])]+=(int(v["success"]),int(not v["success"]))

    def score(self,cue,opts):
        route=self.context(cue)
        table=self.events.sum(axis=0) if route is None else self.events[route]
        output=[]
        for _,doc in opts:
            d=table[self.slots(doc)]
            scores=(d[:,0]+.5)/(d.sum(axis=1)+1)
            output.append(float(scores.mean()) if len(scores) else .5)
        return output

    def bytes(self):
        return self.bindings.tobytes()+self.events.tobytes()


def contextual(fixture,opts,cue):
    item=dict(app=fixture.surface,prompt=fixture.prompt+" Native reading: "+cue)
    packet=cli.positions(item,{fixture.surface:{"options":opts}})[1]
    return item,packet


def state_for(e):
    return {"role-schema":"frozen","familiar-cue":"grounded","masked-cue":"grounded",
            "free-grounded":"grounded","grounded-probe":"grounded","frozen-probe":"frozen",
            "token-probe":"token","self-probe":"self-learned"}.get(e.arm,e.arm)
