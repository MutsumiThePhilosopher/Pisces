"""Prospective same-object pairing and raw-only test panels."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import h05_observable_protocol as previous
from h05_observable_protocol import cli,prior
import h05_paired_native as native
from h05_paired_core import PAIR_FLAG
from h05_prompt_routing import key
from h05_open_learning_core import FEATURES,SLOTS
from ps06_particle_belief import digest

ROOT=Path(__file__).resolve().parent
REG=ROOT/"PREREG/H05-Open-Learning-Paired-Observation-v1.json"
LAST=ROOT/"results/h05-open-learning-observable-context-v1"
TRAIN=("aligned","crossed","anchor-only","raw-only","wrong-history","empty-source","table")
RAW_ARMS=("frozen","aligned","crossed","anchor-only","raw-only","wrong-history","empty-source","peer",
          "table","lexical","canonical")
ALTERNATE_ARMS=("frozen","aligned","crossed","table")
RETENTION_ARMS=("frozen","aligned","crossed","anchor-only","raw-only","wrong-history")
AUTO=("free-auto","forced-raw","no-probe","frozen-probe","table-probe","fixed-retry")


def config():
    return json.loads(REG.read_text())


def signature():
    prior_signatures=json.loads((LAST/"stable-signature.json").read_text())
    history={n:digest(LAST/n) for n in ("freeze.json","verified.json","trajectories.jsonl.gz")}
    if any(prior_signatures[n]!=v for n,v in history.items()):
        raise ValueError("earlier verifiable source episodes changed")
    paths=tuple(ROOT/n for n in ("h05_paired_native.py","h05_paired_protocol.py","h05_paired_core.py","h05_paired_worker.py",
                                 "h05_paired_stream.py","h05_paired_run.py","verify_h05_paired.py"))+(REG,)
    return dict(inherited=previous.signature(),history=history,native=native.identities(),
        catalogue={s:list(x) for s,x in native.OPTIONS.items()},
        sources={p.relative_to(ROOT.parents[1]).as_posix():digest(p) for p in paths})


def old_records():
    from ps06_particle_belief import rows
    archive=LAST/"trajectories.jsonl.gz"
    source,readback={},{}
    by_root={}
    for event in rows(archive):
        root=event["root"]
        if event["phase"]=="source" and event["kind"]=="shared-train":
            by_root.setdefault(root,[]).append(event)
        if (event["panel"]=="element" and event["phase"]=="source-only" and event["kind"]=="causal"
                and event["arm"]=="cue"):
            readback[root,event["fixture_enabled"]]=event
    for r,events in by_root.items():
        if not events or len(events)%2:
            raise ValueError("incomplete ancestral episode pairs")
        source[r]=tuple(events)
    return source,readback


@dataclass(frozen=True)
class Event:
    root:int
    panel:str
    stage:str
    arm:str
    visit:int
    fixture:object


def pair_schedule(seed,root,cfg):
    for surface in native.SURFACES:
        for i in range(cfg["pairs_per_orientation"]):
            yield surface,i,tuple(native.fixture(seed,root,surface,10+i,b,0) for b in (False,True))


def schedule(seed,root,cfg,historical):
    for surface in native.SURFACES:
        for enabled in (False,True):
            sample=native.fixture(seed,root,surface,70,enabled,1+root%2)
            for arm in RAW_ARMS:
                yield Event(root,surface,"raw",arm,70,sample)
            sample=native.fixture(seed,root,surface,85,enabled,1+root%2)
            for arm in ALTERNATE_ARMS:
                yield Event(root,surface,"novel",arm,85,sample)
            sample=native.fixture(seed,root,surface,100,enabled,1+root%2)
            for arm in AUTO:
                yield Event(root,surface,"autonomy",arm,100,sample)
            original=previous.native.Fixture(**historical[root,enabled]["fixture"])
            for arm in RETENTION_ARMS:
                yield Event(root,surface,"retention",arm,50,original)


def event_id(event):
    return dict(root=event.root,panel=event.panel,stage=event.stage,arm=event.arm,visit=event.visit,
                starting_format=event.fixture.enabled)


def positions(seed,event):
    if event.stage=="retention":
        raise ValueError("retention must use the original public catalogue order")
    token=cli.token_hash(f"{seed}/{event.root}/{event.fixture.token}/candidate")
    return np.random.default_rng(token).permutation(6).tolist()


def cards(f,order):
    docs=(previous.native.OPTIONS if f.surface=="element" else native.OPTIONS)[f.surface]
    return [[f"choice-{i}",docs[j]] for i,j in enumerate(order)]


def encode(f,opts,signal):
    result=cli.positions(dict(app=f.surface,prompt=f.prompt),{f.surface:{"options":opts}})[1]
    result[-1,:32]=key(signal)
    return result


def pair_frame(anchor,raw):
    a=np.zeros((SLOTS,FEATURES+2),np.float32)
    a[0,:32]=key(raw)
    a[0,-1]=PAIR_FLAG
    a[-1,:32]=key(anchor)
    return a.ravel()


def channels(arm,own,other):
    anchor=own["anchor"]["observation"]
    raw=own["raw"]["observation"]
    if arm=="raw-only":
        return raw,raw
    if arm=="crossed":
        return anchor,other["raw"]["observation"]
    if arm=="anchor-only":
        return anchor,anchor
    return anchor,raw


class Frequency:
    """A bounded empirical association between a raw reading and familiar phase."""
    def __init__(self):
        self.table=np.zeros((128,2),np.float32)

    def add(self,anchor,raw):
        bucket=cli.token_hash(raw)%len(self.table)
        self.table[bucket,int(anchor=="on")]+=1

    def match(self,raw):
        scores=self.table[cli.token_hash(raw)%len(self.table)]
        return ("on" if scores[1]>scores[0] else "off") if any(scores) else ""


def lexical_phase(raw):
    if raw.startswith("application/"):
        return "on"
    if raw.startswith("text/"):
        return "off"
    return ""


def semantics(phase,opts):
    wanted="disabled" if phase=="on" else "enabled"
    return [float(wanted in cli.tokens(doc)) if phase else 0. for _,doc in opts]


def state_arm(event):
    if event.arm in ("forced-raw","free-auto","no-probe"):
        return "aligned"
    if event.arm in ("canonical","frozen-probe"):
        return "frozen"
    if event.arm=="table-probe":
        return "table"
    return event.arm
