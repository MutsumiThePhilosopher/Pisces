"""Proposal-only motivation for the shared workspace; no I/O, tools or state writes."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite, log2
from typing import Literal


@dataclass(frozen=True)
class Hypothesis:
    id: str
    weight: float
    refs: tuple[str, ...]


@dataclass(frozen=True)
class Probe:
    id: str
    scope: str
    thread: str
    # P(positive observation | rival hypothesis); caller estimates these.
    likelihoods: tuple[tuple[str, float], ...]
    cost: float
    refs: tuple[str, ...]


@dataclass(frozen=True)
class Wander:
    id: str
    scope: str
    thread: str
    cost: float
    refs: tuple[str, ...]
    reason: str = "revisit_linked_experiences"


@dataclass(frozen=True)
class Resources:
    scope: str
    now: int
    available: float
    reserved: float
    authorized_refs: frozenset[str]
    idle: bool = True
    interrupted: bool = False


@dataclass(frozen=True)
class Deferred:
    scope: str
    thread: str
    refs: tuple[str, ...]
    cost: float = 0.0


@dataclass(frozen=True)
class History:
    scope: str
    id: str
    attempts: int = 0
    useful: int = 0
    until: int = 0
    feedback: tuple = ()  # bounded, owner-attested (before, after, outcome)
    tried_pair: bool = False


@dataclass(frozen=True)
class MotivationState:
    history: tuple[History, ...] = ()
    deferred: tuple[Deferred, ...] = ()


@dataclass(frozen=True)
class Proposal:
    kind: Literal["probe", "wander", "resume", "noop"]
    scope: str
    thread: str = ""
    id: str = ""
    refs: tuple[str, ...] = ()
    information_gain: float = 0.0
    cost: float = 0.0
    reason: str = ""


def _entropy(ps):
    return -sum(p * log2(p) for p in ps if p > 0)


def information_gain(hypotheses: tuple[Hypothesis, ...], probe: Probe) -> float:
    """Expected entropy drop for a binary observation; invalid estimates yield zero."""
    ids = [h.id for h in hypotheses]
    probabilities = dict(probe.likelihoods)
    if (len(ids) < 2 or len(set(ids)) != len(ids)
            or len(probabilities) != len(probe.likelihoods)
            or set(probabilities) != set(ids)
            or not all(isfinite(h.weight) and h.weight > 0 for h in hypotheses)
            or not all(isfinite(p) and 0 <= p <= 1 for p in probabilities.values())):
        return 0.0
    # Normalize twice to avoid overflow when weights are large but finite.
    scale = max(h.weight for h in hypotheses)
    weights = [h.weight / scale for h in hypotheses]
    mass = sum(weights)
    prior = [p / mass for p in weights]
    yes = [p * probabilities[id_] for id_, p in zip(ids, prior)]
    no = [p * (1 - probabilities[id_]) for id_, p in zip(ids, prior)]
    pending = 0.0
    for branch in (yes, no):
        prob = sum(branch)
        if prob > 0:
            pending += prob * _entropy([p / prob for p in branch])
    return max(0.0, _entropy(prior) - pending)


def _entry(state, scope, id_):
    return next((h for h in state.history if h.scope == scope and h.id == id_),
                History(scope, id_))


def _refs(*groups):
    return tuple(dict.fromkeys(ref for group in groups for ref in group))


def _eligible(resources, scope, cost, refs):
    return (scope == resources.scope and refs and
            all(ref in resources.authorized_refs for ref in refs) and
            isfinite(cost) and 0 <= cost <= resources.available - resources.reserved)


def defer(state: MotivationState, continuation: Deferred) -> MotivationState:
    """Preserve an existing suspended thread supplied by the owner."""
    keep = tuple(row for row in state.deferred
                 if (row.scope, row.thread) != (continuation.scope, continuation.thread))
    return replace(state, deferred=(*keep, continuation))


def nominate(resources: Resources, state: MotivationState,
            hypotheses: tuple[Hypothesis, ...] = (), probes: tuple[Probe, ...] = (),
            wanders: tuple[Wander, ...] = (), *, min_gain: float = 0.02) -> tuple[Proposal, ...]:
    """Enumerate reversible eligible proposals without choosing a board winner."""
    def noop(reason):
        return (Proposal("noop", resources.scope, reason=reason),)
    if resources.interrupted or not resources.idle:
        return noop("foreground_active")
    if (not all(isfinite(x) and x >= 0 for x in (resources.available, resources.reserved, min_gain))
            or resources.available <= resources.reserved):
        return noop("resource_reserved")
    resumes = []
    for prior in state.deferred:
        if prior.thread and _eligible(resources, prior.scope, prior.cost, prior.refs):
            resumes.append(Proposal("resume", prior.scope, prior.thread, refs=prior.refs,
                            cost=prior.cost, reason="resume_existing_thread"))
    hyp_refs = _refs(*(h.refs for h in hypotheses))
    ranked = []
    for probe in probes:
        refs = _refs(probe.refs, hyp_refs)
        hist = _entry(state, probe.scope, probe.id)
        if (not probe.id or not probe.thread or not probe.refs or not all(h.refs for h in hypotheses)
                or not _eligible(resources, probe.scope, probe.cost, refs)
                or resources.now < hist.until):
            continue
        gain = information_gain(hypotheses, probe)
        if gain > 0 and gain >= min_gain:
            reliability = (hist.useful + 1) / (hist.attempts + 2)
            score = gain * reliability / (1 + probe.cost)
            ranked.append((score, Proposal("probe", probe.scope, probe.thread, probe.id, refs,
                                          gain, probe.cost, "distinguishes_rivals")))
    # Only an existing, grounded thread may receive an idle revisit. Repeated
    # unproductive revisits are deprioritized, not converted into facts.
    eligible = []
    for row in wanders:
        refs = _refs(row.refs)
        hist = _entry(state, row.scope, row.id)
        if (row.id and row.thread and len(refs) >= 2
                and _eligible(resources, row.scope, row.cost, refs)
                and resources.now >= hist.until):
            eligible.append(((hist.attempts - hist.useful, hist.attempts, row.cost, row.id, row.thread),
                             Proposal("wander", row.scope, row.thread, row.id, refs,
                                      cost=row.cost, reason=row.reason)))
    result=tuple(resumes)+tuple(p for _,p in sorted(ranked,key=lambda pair:
        (-pair[0], pair[1].id, pair[1].thread)))+tuple(p for _,p in sorted(eligible,key=lambda pair:pair[0]))
    return result or noop("no_grounded_eligible_candidate")


def propose(resources: Resources, state: MotivationState,
            hypotheses: tuple[Hypothesis, ...] = (), probes: tuple[Probe, ...] = (),
            wanders: tuple[Wander, ...] = (), *, min_gain: float = 0.02) -> Proposal:
    """Legacy single producer; preserve prior precedence."""
    return nominate(resources,state,hypotheses,probes,wanders,min_gain=min_gain)[0]



def settle(state: MotivationState, proposal: Proposal, now: int,
           outcome: Literal["useful", "unchanged", "interrupted", "resumed"],
           *, base_cooldown: int = 60) -> MotivationState:
    """Record an owner-attested outcome; never infer a tool result from a proposal.

    The owner is responsible for idempotent application of actual journal outcomes
    and for supplying authorized refs. No hypothesis weights are mutated here.
    """
    if outcome not in ("useful", "unchanged", "interrupted", "resumed") or base_cooldown < 1:
        raise ValueError("motivation_outcome")
    if proposal.kind == "noop":
        return state
    if outcome == "interrupted":
        return defer(state, Deferred(proposal.scope, proposal.thread, proposal.refs, proposal.cost))
    if proposal.kind == "resume":
        if outcome != "resumed":
            return state
        return replace(state, deferred=tuple(row for row in state.deferred
            if (row.scope, row.thread) != (proposal.scope, proposal.thread)))
    if outcome == "resumed":
        return state
    current = _entry(state, proposal.scope, proposal.id)
    attempts = current.attempts + 1
    useful = current.useful + (outcome == "useful")
    multiplier = 1 if outcome == "useful" else 2 ** min(5, attempts - useful)
    updated = History(current.scope, current.id, attempts, useful,
                      max(current.until, now + base_cooldown * multiplier))
    keep = (row for row in state.history if (row.scope, row.id) != (current.scope, current.id))
    return replace(state, history=(*keep, updated))


def settle_verified(state,proposal,now,outcome,refs=(),*,completed=False):
    """Unknown attempts do not teach a negative; short neutral anti-spin only."""
    if outcome in ("interrupted","resumed") or proposal.kind in ("noop","resume"):
        return settle(state,proposal,now,outcome if outcome!="unknown" else "unchanged")
    current=_entry(state,proposal.scope,proposal.id)
    feedback=tuple(tuple(x) for x in current.feedback)
    known=outcome in ("useful","unchanged") and len(refs)==2
    if known and any(x[1]==refs[1] for x in feedback):
        return state
    if known:
        feedback=(*feedback,(*refs,outcome))[-8:]
    updated=replace(current,attempts=current.attempts+int(known),
                    useful=current.useful+int(known and outcome=="useful"),
                    until=max(current.until,now+60),feedback=feedback,
                    tried_pair=current.tried_pair or (completed and (proposal.reason=="explore_grounded_relation" or
                               proposal.kind=="probe" and known)))
    return replace(state,history=tuple(x for x in state.history if
                   (x.scope,x.id)!=(current.scope,current.id))+(updated,))


def interest(state,proposal,valid=lambda r:True):
    """Only still-current verified evidence affects synthetic priority."""
    current=_entry(state,proposal.scope,proposal.id)
    saturation=0.
    for a,b,outcome in current.feedback:
        if not (valid(a) and valid(b)):
            return .84
        saturation=saturation*.5 if outcome=="useful" else saturation+.25*(1-saturation)
    return .84*(1-.8*saturation)
