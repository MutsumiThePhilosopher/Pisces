"""Offline selection prototype. Cards are untrusted unless matched to a producer snapshot."""

import json
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",",":"),
                      allow_nan=False).encode()


@dataclass(frozen=True)
class Unit:
    """Producer-owned manifest. Optional children name their prerequisite unit."""
    id: str
    cards: tuple[str,...]
    scope: tuple[str,...]
    # Canonical root ids and versions, independent of model-supplied card names.
    roots: tuple[tuple[str,int],...]
    lane: str
    factor: float
    parent: str | None = None
    # Producer attests to exact payload and refs; changes need a new nomination.
    payload: str = ""


def fingerprint(cards):
    return sha256(encode(cards)).hexdigest()


def candidate_version(scope, lane, roots):
    # Presentation content and transient proposal IDs are not evidence versions.
    return fingerprint([sorted(scope),lane,sorted((root,rev) for root,rev in roots)])


def has_material(body):
    if isinstance(body,str):
        return bool(body.strip())
    if isinstance(body,(tuple,list)):
        return any(has_material(v) for v in body)
    if isinstance(body,dict):
        return any(has_material(v) for v in body.values())
    return body is not None  # numeric observations and false may be evidence


def select(cards, units, live, *, slots, byte_cap, debt=None, candidate_debt=None):
    if type(slots) is not int or type(byte_cap) is not int or min(slots,byte_cap)<0:
        raise ValueError("invalid capacity")
    index={c["id"]:c for c in cards}
    by_id={u.id:u for u in units}
    if len(index)!=len(cards) or len(by_id)!=len(units):
        raise ValueError("duplicate identity")
    members=[cid for u in units for cid in u.cards]
    if len(set(members))!=len(members):
        raise ValueError("card shared by competing units")
    pending, reasons={}, {}
    for u in units:
        if u.parent and (u.parent not in by_id or by_id[u.parent].parent
                         or by_id[u.parent].scope != u.scope):
            reasons[u.id]="bad_parent"
            continue
        rootset=dict(u.roots)
        if (not u.cards or not u.roots or not u.scope or tuple(sorted(set(u.scope)))!=u.scope
                or len(rootset)!=len(u.roots) or not isfinite(u.factor)
                or any(type(rev) is not int or rev<1 or live.get(root)!=rev
                       for root,rev in u.roots)):
            reasons[u.id]="ineligible_source"
            continue
        seq=[index.get(cid) for cid in u.cards]
        if (not all(seq) or any(set(c["scope"])!=set(u.scope) for c in seq)
                or {r for c in seq for r in c["refs"]}!=set(rootset)
                or fingerprint(seq)!=u.payload):
            reasons[u.id]="unverified_cards"
            continue
        pending[u.id]=seq
    selected, claimed, out=[],{},[]
    debt=debt or {}
    candidate_enabled=candidate_debt is not None
    candidate_debt=candidate_debt or {}
    used=set()
    def fits(batch):
        return len(out)+len(batch)<=slots and len(encode(out+batch))<=byte_cap
    eligible=set()
    def lane_key(u):
        return (u.scope,u.lane)
    for u in units:
        batch=pending.get(u.id)
        if not u.parent and batch and fits(batch):
            eligible.add(lane_key(u))
    # When candidates share roots, nominate only the deterministic baseline
    # representative for debt. A relabeled/overlapping copy cannot age.
    versions={}
    recall_roots={}
    for u in (sorted(units,key=lambda row:(-row.factor,row.id)) if candidate_enabled else ()):
        batch=pending.get(u.id)
        if (u.parent or u.lane!="recall" or not batch or not fits(batch)
                or not all(has_material(c.get("body")) for c in batch)):
            continue
        occupied=recall_roots.setdefault(u.scope,set())
        roots={root for root,_ in u.roots}
        if occupied.intersection(roots):
            continue
        occupied.update(roots)
        versions[u.id]=(u.scope,candidate_version(u.scope,u.lane,u.roots))

    def rank(u):
        lane_wait=debt.get(lane_key(u),0)
        wait=candidate_debt.get(versions.get(u.id),0)
        return (-max(lane_wait if lane_wait>=3 else 0,wait if wait>=3 else 0),
                -wait if wait>=3 else 0,-u.factor,u.id)
    ordered=sorted((by_id[i] for i in pending if not by_id[i].parent),key=rank)
    extras=sorted((by_id[i] for i in pending if by_id[i].parent),key=rank)
    for u in (*ordered,*extras):
        if u.parent and u.parent not in used:
            reasons[u.id]="parent_not_selected"
            continue
        batch=pending[u.id]
        seen=claimed.setdefault(u.scope,set())
        if seen.intersection(r for r,_ in u.roots):
            reasons[u.id]="same_evidence"
        elif not fits(batch):
            reasons[u.id]="capacity"
        else:
            out.extend(batch)
            seen.update(r for r,_ in u.roots)
            used.add(u.id)
            selected.append(dict(id=u.id,scope=u.scope,roots=u.roots,lane=u.lane,
                                 parent=u.parent,cards=batch))
            reasons[u.id]="selected"
    # Detach the output from mutable input objects before it can be projected.
    result=dict(selected=selected,reasons=reasons,eligible=sorted(eligible))
    if candidate_enabled:
        result["candidate_eligible"]=sorted(versions.values())
    return json.loads(encode(result))


def project(decision, authorized, live):
    """Project a completed decision, never elect again during rendering."""
    output=[]
    shown=set()
    for group in decision["selected"]:
        if ((not group["parent"] or group["parent"] in shown)
                and set(group["scope"])<=set(authorized)
                and all(live.get(root)==rev for root,rev in group["roots"])):
            output.append(group)
            shown.add(group["id"])
    return json.loads(encode(output))
