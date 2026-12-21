"""Evaluator-only F07 extension: explicitly visible old/new context cues.
Do not import this module in a model/worker. Models receive event/query arrays only.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal
import hashlib
import numpy as np
from p01_schema import (
    event, query, decode_event, decode_query, EVENT_DIM, QUERY_DIM, UNKNOWN,
)

# Independent stream prefixes; unrelated to existing foundation RNG or old P0.
HISTORY_NS = {"train": 0x7A11, "dev": 0x7A22, "diagnostic": 0x7A33,
              "confirm_iid": 0x7A44, "confirm_combo": 0x7A55}
QUERY_SALT = 0xB070
NVALUES = 8
ACTIONS = tuple(range(4))
SLOPES = (1,3,5,7)
Mode = Literal["association","affine"]
# These relation cues are part of public protocol, not hidden truth.
RELATION = {"association":0, "affine":1}

@dataclass(frozen=True)
class SupportWorld:
    old: np.ndarray          # visible events before support, float32
    support: np.ndarray      # visible new context examples and distractors
    donor_support: np.ndarray   # same prior and context, all new rule labels differ
    old_context: int
    new_context: int
    mode: Mode
    observed_new_actions: tuple[int, ...]  # evaluator metadata
    split: str
    source_group: str

@dataclass(frozen=True)
class SupportQueries:
    features: np.ndarray
    truth_before: np.ndarray
    truth_after: np.ndarray
    truth_donor: np.ndarray
    strata: tuple[str, ...]
    # Labels never travel with features to sealed worker.

def _rng(split: str, seed: int, salt: int = 0):
    if split not in HISTORY_NS:
        raise ValueError("unknown split")
    return np.random.default_rng(np.random.SeedSequence([HISTORY_NS[split], int(seed),salt]))

def rule_table(m: int, b: int):
    return tuple((m*a+b)%NVALUES for a in ACTIONS)

def _table(split, rng, mode, donor=False, table=None):
    if mode=="association":
        if donor:
            return tuple((x+1)%NVALUES for x in table)
        return tuple(int(x) for x in rng.integers(NVALUES,size=4))
    # Every slope and intercept appears in training; odd joint parity held out.
    parity=1 if split=="confirm_combo" else 0
    possible=[(m,b) for i,m in enumerate(SLOPES) for b in range(NVALUES)
              if (i+b)%2==parity]
    if donor:
        # Choose donor with same slope, intercept shifted by 2, all outputs
        # change; donor remains in same parity-defined split. No query needed.
        m,b=next((m,b) for m,b in possible if rule_table(m,b)==table)
        return rule_table(m,(b+2)%NVALUES)
    m,b=possible[int(rng.integers(len(possible)))]
    return rule_table(m,b)

def sample_support(split: str, seed: int, mode: Mode, distractors=0) -> SupportWorld:
    if mode not in RELATION or not 0<=distractors<=64:
        raise ValueError("unsupported mode or distractors")
    if split=="confirm_combo" and mode!="affine":
        raise ValueError("arbitrary association has no held-out affine combination")
    rng=_rng(split,seed)
    oldctx,newctx=map(int,rng.choice(16,size=2,replace=False))
    r=RELATION[mode]
    prior=_table(split,rng,mode)
    new=_table(split,rng,mode)
    donor=_table(split,rng,mode,True,new)
    observed=tuple(map(int,rng.permutation(4)))
    if mode=="affine":
        # Adjacent modular differences must be odd, so two examples identify one
        # affine rule under the public odd-slope rule family. No future q drawn.
        opts=[(a,b) for a in ACTIONS for b in ACTIONS if (a-b)%2==1]
        observed=opts[int(rng.integers(len(opts)))]
    def make_examples(ctx,ordered,values,times):
        return [event("RULE_OBS",entity=ctx,relation=r,value=values[a],action=a,elapsed=t)
                for a,t in zip(ordered,times)]
    old_order=tuple(map(int,rng.permutation(4)))
    old=make_examples(oldctx,old_order,prior,tuple(map(int,rng.integers(1,6,size=4))))
    ts=tuple(map(int,rng.integers(1,6,size=len(observed))))
    support=make_examples(newctx,observed,new,ts)
    donor_support=make_examples(newctx,observed,donor,ts)
    # Same irrelevant events, positions, elapsed time in both new histories.
    # Context information is visible, but distractors explicitly do not supply
    # rule examples; optional unrelated rule context is a genuine extra burden.
    spare=tuple(i for i in range(16) if i not in (oldctx,newctx))
    for n in range(distractors):
        context=int(rng.choice(spare))
        t=int(rng.integers(1,6))
        noise=event("DISTRACTOR" if n%2==0 else "RULE_OBS",entity=context,relation=r,
                    value=int(rng.integers(8)),action=int(rng.integers(4)),elapsed=t)
        # Insertion may follow any observed event, including prefix/suffix.
        idx=int(rng.integers(len(support)+1))
        support.insert(idx,noise); donor_support.insert(idx,noise.copy())
    world=SupportWorld(np.stack(old),np.stack(support),np.stack(donor_support),
                       oldctx,newctx,mode,observed,split,f"f07ctx:{split}:{seed}:{mode}")
    assert world.old.shape[1]==EVENT_DIM and world.support.shape[1]==EVENT_DIM
    return world

def visible_oracle_reference(history, q):
    """Known public task rules, observed examples only. This is B2, not a neuron."""
    qd=decode_query(q)
    if qd["op"]!="RULE" or qd["entity"] is None or len(qd["actions"])!=1:
        return UNKNOWN
    r=qd["relation"]; ctx=qd["entity"]; a=qd["actions"][0]
    if r not in RELATION.values():
        return UNKNOWN
    observed={}
    for x in history:
        d=decode_event(x)
        if d["op"]=="RULE_OBS" and d["entity"]==ctx and d["relation"]==r:
            if d["action"] is not None and d["value"] is not None:
                observed[d["action"]]=d["value"]
    if r==RELATION["association"]:
        return observed.get(a,UNKNOWN)
    if not observed:
        return UNKNOWN
    # Ignore split information. Enumerate complete public hypothesis family.
    vals={rule_table(m,b)[a] for m in SLOPES for b in range(8)
          if all(rule_table(m,b)[k]==v for k,v in observed.items())}
    return next(iter(vals)) if len(vals)==1 else UNKNOWN


def _visible_rules(history):
    # Cache visible rule records only inside evaluator; no model access.
    records={}
    for x in history:
        d=decode_event(x)
        if d["op"]=="RULE_OBS" and d["entity"] is not None and d["relation"] in RELATION.values():
            if d["action"] is not None and d["value"] is not None:
                records.setdefault((d["entity"],d["relation"]),{})[d["action"]]=d["value"]
    return records

def _oracle_from_rules(records,q):
    qd=decode_query(q)
    if qd["op"]!="RULE" or qd["entity"] is None or len(qd["actions"])!=1:
        return UNKNOWN
    r=qd["relation"];ctx=qd["entity"];a=qd["actions"][0]
    if r not in RELATION.values():return UNKNOWN
    observed=records.get((ctx,r),{})
    if r==RELATION["association"]:return observed.get(a,UNKNOWN)
    if not observed:return UNKNOWN
    vals={rule_table(m,b)[a] for m in SLOPES for b in range(8)
          if all(rule_table(m,b)[k]==v for k,v in observed.items())}
    return next(iter(vals)) if len(vals)==1 else UNKNOWN

def visible_oracle(history,q):
    return _oracle_from_rules(_visible_rules(history),q)

def sample_queries_after_encoding(world: SupportWorld, query_seed: int) -> SupportQueries:
    """Call only after OLD and SUPPORT snapshots have been encoded/validated."""
    rng=_rng(world.split,query_seed,QUERY_SALT)
    relation=RELATION[world.mode]
    old_actions=tuple(map(int,rng.permutation(4)))
    new_actions=tuple(map(int,rng.permutation(4)))
    items=[]
    labels_old=[];labels_full=[];labels_donor=[];strata=[]
    hist=np.concatenate([world.old,world.support],axis=0)
    donor=np.concatenate([world.old,world.donor_support],axis=0)
    prior_rules=_visible_rules(world.old)
    hist_rules=_visible_rules(hist)
    donor_rules=_visible_rules(donor)
    # Query each context independently; evaluation queries never modify history.
    for ctx,actions in ((world.old_context,old_actions),(world.new_context,new_actions)):
        for a in actions:
            q=query("RULE",entity=ctx,relation=relation,actions=(a,))
            items.append(q)
            labels_old.append(_oracle_from_rules(prior_rules,q))
            labels_full.append(_oracle_from_rules(hist_rules,q))
            labels_donor.append(_oracle_from_rules(donor_rules,q))
            strata.append("old" if ctx==world.old_context else
                          "new_seen" if a in world.observed_new_actions else "new_unseen")
    result=SupportQueries(np.stack(items),np.asarray(labels_old,dtype=np.int64),
                          np.asarray(labels_full,dtype=np.int64),np.asarray(labels_donor,dtype=np.int64),
                          tuple(strata))
    # Identical query vectors; only support values differ for new context.
    for j,st in enumerate(strata):
        assert result.truth_after[j]!=UNKNOWN
        if st=="old":
            assert result.truth_after[j]==result.truth_before[j]==result.truth_donor[j]
        else:
            assert result.truth_before[j]==UNKNOWN
            assert result.truth_after[j]!=result.truth_donor[j]
    return result

def world_hash(world: SupportWorld):
    h=hashlib.sha256()
    h.update(world.source_group.encode())
    for a in (world.old,world.support,world.donor_support):
        h.update(a.astype("<f4").tobytes())
    return h.hexdigest()
