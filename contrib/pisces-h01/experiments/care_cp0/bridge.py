"""Offline, proposal-only adapter to the production attention selector.

No journal writes, action construction, network, or ownership privileges.
`allowed_refs` is supplied by the experimental owner, not the model.
Real journal verification, atomic admission, and production integration remain pending.
"""
from pisces_h01.continuity.cognition_attention import select
from .gaps import propose_gaps
from .contracts import Snapshot

def nominations(snapshot: Snapshot, *, allowed_refs: frozenset[str],
                rejected=frozenset(), max_candidates=4):
    active_refs = frozenset(e.ref for e in snapshot.visible_events
                            if e.subject == snapshot.subject and e.scope == snapshot.scope
                            and e.at <= snapshot.now)
    usable = active_refs & allowed_refs
    return tuple({
        "id": "care:" + g.id,
        "kind": "coverage_gap",
        "refs": tuple(g.evidence_refs),
        "scope": (g.scope,),
        "priority": float(g.information_value),
        "question": g.id,
        "body": {"key": g.key, "question": g.question, "reason": g.reason,
                 "subject": g.subject, "permission": "internal_candidate_only"}
    } for g in propose_gaps(snapshot, rejected=rejected, max_candidates=max_candidates)
        if g.subject == snapshot.subject and g.scope == snapshot.scope
        and g.evidence_refs and set(g.evidence_refs) <= usable)

def choose(snapshot, *, allowed_refs, other_candidates=(), rejected=frozenset(),
           wait_age=None, lane_age=None, slots=4, bytes_budget=4096):
    """Use the existing attention selector, never create an autonomous executor.

    Caller owns other candidate validation. Care candidates cannot grant any
    tool authority, and no output from this harness is sent to a user.
    """
    care = nominations(snapshot, allowed_refs=frozenset(allowed_refs), rejected=rejected)
    return select(wait_age or {}, [*other_candidates, *care],
                  trusted_refs=frozenset(allowed_refs), slots=slots,
                  bytes_budget=bytes_budget, lane_age=lane_age)

def still_current(card, snapshot, *, allowed_refs, rejected=frozenset()):
    """Recompute at the current snapshot before considering an internal proposal."""
    return any(card == candidate for candidate in nominations(
        snapshot, allowed_refs=frozenset(allowed_refs), rejected=rejected))
