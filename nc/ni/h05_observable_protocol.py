"""Freeze native cue trials without giving the model a workflow identifier."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import h05_adverse_protocol as prior_trial
from h05_adverse_protocol import cli,prior
from h05_open_learning_core import FEATURES,SLOTS
from h05_prompt_routing import key
import h05_observable_native as native
from ps06_particle_belief import digest

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Observable-Context-v1.json"
LAST=ROOT/"results/h05-open-learning-adverse-feedback-v1"
CAUSAL=("cue","masked","shuffled","recoded","verbatim","wrong-history","exchanged-keys","zero",
        "hash","dense","recent","semantic")
AUTO=("auto","disagreement","always-probe","no-probe","always-hash","always-dense",
      "always-recent","always-semantic","fixed-retry","always-zero")
TRAIN_ACTIONS=(native.ENABLE,native.DISABLE,native.DAMAGE)
MODEL_KIND={"model":"prototype","crossed":"prototype","empty":"prototype","hash":"hash","dense":"dense"}
LEARNABLE={"auto":"model","disagreement":"model","always-probe":"model","no-probe":"model","always-hash":"hash",
           "always-dense":"dense","always-recent":"recent","always-zero":"empty"}
PHASES=("source-only","matched-target","self-taught")


def config():
    return json.loads(REG.read_text())


def signature():
    old=json.loads((LAST/"stable-signature.json").read_text())
    prior_results={n:digest(LAST/n) for n in ("freeze.json","verified.json")}
    if any(old[n]!=value for n,value in prior_results.items()):
        raise ValueError("previous criteria changed")
    files=tuple(ROOT/n for n in ("h05_observable_native.py","h05_observable_protocol.py",
                                  "h05_observable_run.py","verify_h05_observable.py"))+(REG,)
    return dict(previous=prior_results,inherited=prior_trial.signature(),native=native.binaries(),
                options={n:list(v) for n,v in native.OPTIONS.items()},
                sources={f.relative_to(ROOT.parents[1]).as_posix():digest(f) for f in files})


@dataclass(frozen=True)
class Event:
    kind:str
    phase:str
    panel:str
    visit:int
    arm:str
    fixture:native.Fixture


def schedule(seed,root,cfg):
    def event(kind,phase,panel,visit,arm,enabled,wording):
        return Event(kind,phase,panel,visit,arm,native.fixture(seed,root,panel,visit,enabled,wording))
    for i in range(cfg["source_visits_per_state"]):
        for enabled in (False,True):
            yield event("shared-train","source","element",10+i,"shared",enabled,0)
    for panel in native.SURFACES:
        for stage,t in zip(PHASES,(50,80,110),strict=True):
            if stage=="matched-target":
                for i in range(cfg["matched_visits_per_state"]):
                    for enabled in (False,True):
                        yield event("shared-train",stage,panel,65+i,"shared",enabled,0)
            if stage=="self-taught":
                for i in range(cfg["self_visits_per_state"]):
                    for enabled in (False,True):
                        for a in AUTO:
                            yield event("self-train",stage,panel,95+i,a,enabled,0)
            for enabled in (False,True):
                for a in (CAUSAL if stage!="self-taught" else ()):
                    yield event("causal",stage,panel,t,a,enabled,1+root%2)
                for a in AUTO:
                    yield event("autonomy",stage,panel,t,a,enabled,1+root%2)
        for enabled in (False,True):
            source=native.fixture(seed,root,"element",50,enabled,1+root%2)
            for a in CAUSAL:
                yield Event("causal","matched-retention",panel,50,a,source)
            for a in AUTO:
                yield Event("autonomy","online-retention",panel,50,a,source)


def event_id(event,root):
    return dict(root=root,kind=event.kind,phase=event.phase,panel=event.panel,visit=event.visit,
                arm=event.arm,fixture_enabled=event.fixture.enabled)


def presentation(seed,root,fixture):
    h=cli.token_hash(f"{seed}/{root}/{fixture.token}/presentation")
    return np.random.default_rng(h).permutation(len(native.OPTIONS[fixture.surface])).tolist()


def canonical_cue(probe):
    return "" if probe is None else ("on" if probe["cue"] else "off")


def causal_cue(arm,probe,other):
    if arm=="masked":
        return ""
    if arm=="shuffled":
        return canonical_cue(other)
    if arm=="recoded":
        return "enabled" if probe["cue"] else "disabled"
    if arm=="verbatim":
        return probe["raw"]
    return canonical_cue(probe)


def options(fixture,positions):
    return [[f"choice-{j}",native.OPTIONS[fixture.surface][i]] for j,i in enumerate(positions)]


def encode(fixture,cards,cue,kind):
    prompt=fixture.prompt
    if kind=="dense" and cue:
        prompt+=" Native observation: "+cue
    obs=cli.positions(dict(app=fixture.surface,prompt=prompt),{fixture.surface:{"options":cards}})[1]
    if kind!="dense":
        obs[-1,:32]=key(cue)
    return obs


def feedback_packet(fixture,cards,cue,kind,examples):
    rows=np.zeros((SLOTS,FEATURES+2),np.float32)
    source=encode(fixture,cards,cue,kind)
    for j,r in enumerate(examples):
        rows[j]=source[r["position"]]
        rows[j,-1]=2 if r["success"] else 1
    if kind!="dense":
        rows[-1,:32]=source[-1,:32]
    return rows.ravel()


class CueRecent:
    """A 1 KiB recency table keyed by cue and public description."""
    def __init__(self):
        self.table=np.zeros((2,64,2),np.float32)

    @staticmethod
    def bucket(card):
        return cli.token_hash(card[1])%64

    def append(self,cue,cards,examples):
        for sample in examples:
            self.table*=.96
            z=self.bucket(cards[sample["position"]])
            lane=int(cue=="on")
            self.table[lane,z]+=(int(sample["success"]),int(not sample["success"]))

    def scores(self,cue,cards):
        seen=self.table[int(cue=="on")] if cue in ("on","off") else self.table.sum(axis=0)
        output=[]
        for c in cards:
            a,b=seen[self.bucket(c)]
            output.append(float((a+.5)/(a+b+1)))
        return output


def semantic(cue,cards):
    """Declared simple rule from the same public words, independent of app or action ID."""
    desired="disabled" if cue=="on" else "enabled"
    return [float(desired in cli.tokens(row[1])) if cue else 0.0 for row in cards]


def swapped_keys(state):
    return dict(fast=state["fast"],trace=state["trace"],keys=state["keys"][::-1].copy())


def policy_state(arm):
    if arm=="wrong-history":
        return "crossed"
    if arm in ("zero","always-zero"):
        return "empty"
    if arm in ("hash","always-hash"):
        return "hash"
    if arm in ("dense","always-dense"):
        return "dense"
    if arm in ("recent","always-recent"):
        return "recent"
    if arm in ("semantic","always-semantic","fixed-retry"):
        return arm
    return "model"


def pure_choices(presentation,used):
    return [i for i,a in enumerate(presentation) if i not in used and a not in (native.INSPECT,native.OTHER)]


def ranked(proof,allowed):
    return next(i for i in proof["order"] if i in allowed)
