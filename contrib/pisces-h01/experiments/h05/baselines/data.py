"""P0 synthetic public-symbol event codec and separately owned truth generator.

An agent sees only float32 event features and the current query, not evaluator truth.
Names are public symbols, hashed deterministically without an inverse dictionary.
The codec is structured, NOT a learned natural-language encoder.
"""
from __future__ import annotations
import hashlib
import itertools
import json
from dataclasses import dataclass
import numpy as np

from schema import D,NCLASS,NENTITY,OPS,SCHEMA,bucket,encode,tick_features
VALUES = tuple(range(NCLASS))
FAMILIES = ("delay", "relation", "dynamic")
TRANSFER = "twohop"
RULES_RAW = tuple(itertools.permutations(range(4)))
RULES = tuple(RULES_RAW[int(i)] for i in np.random.default_rng(9511).permutation(24))
RULE_SPLITS = {"train": RULES[:16], "valid": RULES[16:20], "test": RULES[20:]}
PHRASES = {
 "train":{"set":"{a} stores {v}", "correct":"replace {a} with {v}", "link":"{a} follows {b}",
         "rule":"motion {m} has increment {v}", "move":"{a} motion {m}"},
 "valid":{"set":"register {v} at {a}", "correct":"amend {a}: {v}", "link":"from {a} go to {b}",
         "rule":"increment for {m}: {v}", "move":"apply {m} to {a}"},
 "test":{"set":"observed {a} now {v}", "correct":"{a} was revised, value {v}", "link":"edge {a} toward {b}",
         "rule":"{m} moves by {v}", "move":"{a} underwent {m}"},
}
@dataclass
class VisibleHistory:
    world: str
    source: str
    family: str
    events: list
    # This object belongs to data/encoding lane. Not allowed in closed query worker.
    text: list

@dataclass
class Truth:
    names: tuple
    states: dict
    links: dict
    rule: tuple
    # Separate evaluator-owned state; never passed to observation/readout.

@dataclass
class ScoredCase:
    # Returned to training/evaluator only; model receives events and then query separately.
    history: VisibleHistory
    query: np.ndarray
    expected: int
    query_text: str

def history(seed: int, split: str, family: str, length=18):
    if split not in RULE_SPLITS or family not in FAMILIES+ (TRANSFER,): raise ValueError("domain")
    # Namespace ensures source/world names never overlap train, valid, test.
    offset = {"train": 4, "valid":5, "test":6}[split]
    rng=np.random.default_rng(np.random.SeedSequence([seed,offset,99]))
    family_base="relation" if family==TRANSFER else family
    world=f"{split}:{family}:{seed}"
    names=[]
    while len(names)<4:
        n=f"{split}-{rng.integers(2**52):013x}"
        if bucket(n) not in [bucket(m) for m in names]: names.append(n)
    states={}; links={}; events=[]; texts=[]
    rule=RULE_SPLITS[split][int(rng.integers(len(RULE_SPLITS[split])))]
    def append(op,a=None,b=None,v=None,m=None):
        dt=int(rng.integers(1,6))
        events.append(encode(op,a,b,v,m,elapsed=dt))
        texts.append(PHRASES[split][op].format(a=a,b=b,v=v,m=m)+f" (dt={dt})")
        if op in ("set","correct"): states[a]=int(v)
        elif op=="link": links[a]=b
        elif op=="move": states[a]=(states[a]+rule[m])%4
        elif op=="rule": pass
    for i in rng.permutation(len(names)):
        append("set",names[i],v=int(rng.integers(4)))
    if family_base=="relation":
        # Cycle ensures every source has 2-hop target, but random direction/order.
        seq=rng.permutation(names)
        for i in rng.permutation(len(names)):
            append("link",str(seq[i]),str(seq[(i+1)%len(names)]))
    if family_base=="dynamic":
        for m in rng.permutation(4): append("rule",v=rule[m],m=int(m))
    while len(events)<length:
        a=names[int(rng.integers(len(names)))]
        if family_base=="dynamic" and rng.random()<.7:
            append("move",a,m=int(rng.integers(4)))
        elif family_base=="relation" and rng.random()<.15:
            b=names[int(rng.integers(len(names)))]
            append("link",a,b)
        else:
            append("correct" if rng.random()<.5 else "set",a,v=int(rng.integers(4)))
    return VisibleHistory(world, f"{world}:source",family,events,texts), Truth(tuple(names),states,links,rule)

def score_query(h: VisibleHistory, truth: Truth, seed: int):
    # Separate entropy from history generator, meaning earlier encoding cannot see query.
    rng=np.random.default_rng(np.random.SeedSequence([seed,2026,77]))
    a=truth.names[int(rng.integers(len(truth.names)))]
    f=h.family
    if f=="delay":
        q=encode("state",a); target=a; y=truth.states[target]; desc=f"value at {a}?"
    elif f in ("relation","twohop"):
        steps=1 if f=="relation" else 2
        q=encode("follow",a,hops=steps); target=a
        for _ in range(steps): target=truth.links[target]
        y=truth.states[target]
        desc=f"after {steps} edge(s) from {a}, value?"
    else:
        m=int(rng.integers(4))
        q=encode("predict",a,action=m)
        y=(truth.states[a]+truth.rule[m])%NCLASS
        desc=f"if {a} now moves {m}, expected value?"
    return ScoredCase(h,q,int(y),desc)

def make_case(seed,split,family,length=18):
    h,t=history(seed,split,family,length)
    return score_query(h,t,seed)

def paired_counterfactual(case: ScoredCase):
    """Replace each visible set/correction value by +1 mod4; same visible query.
    Actual labels shift +1 (all movements and graph relations unchanged).
    Kept wholly inside evaluator. Not a model solver or second fact source.
    """
    hx=[]
    for x in case.history.events:
        z=x.copy()
        if z[OPS["set"]] or z[OPS["correct"]]: z[25:29]=np.roll(z[25:29],1)
        hx.append(z)
    return hx, (case.expected+1)%NCLASS

def dataset(split,n_per_family,length,include_transfer=False):
    # Families occupy disjoint seeds and source ids even when count changes.
    return [make_case(100_000*(k+1)+i,split,f,length)
            for k,f in enumerate(FAMILIES+((TRANSFER,) if include_transfer else ()))
            for i in range(n_per_family)]

def arrays(cases):
    return (np.stack([np.stack(c.history.events) for c in cases]),
            np.stack([c.query for c in cases]),
            np.asarray([c.expected for c in cases],dtype=np.int64))

if __name__=="__main__":
    print(json.dumps(SCHEMA,indent=2))
