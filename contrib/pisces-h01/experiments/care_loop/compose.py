"""Compose C01, C02.1, and C03's input without a second source of truth.

This adapter works on a host-supplied synthetic admitted view. It is not
imported by formal Pisces, does not access a model, and does not execute.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from ..care_cp0.world import project
from ..care_c021.contracts import Case, Finding
from ..care_c021.relational import train, predict
from ..care_c021.utility import train_feedback, assess
from .contracts import Opportunity

@dataclass(frozen=True)
class ProposalView:
    case: Case | None
    finding: Finding
    decision: object | None
    opportunity: Opportunity | None

def propose(events, episodes, feedback, *, subject, scope, now, goal_key,
            allowed_refs, urgency=0.4, helpability=0.7, engine="relational", utility_mode="exact"):
    """One bounded proposal from an explicitly stated goal and admitted facts.

    `goal_key` identifies an owner-supplied field, not a discovered concern.
    Historical episode/feedback lists must contain only past settled data;
    the caller's current allowset is checked again. Actual deferral, execution
    permission and signed Journal integration are separate mechanisms.
    """
    allowed = frozenset(allowed_refs)
    if not (0 <= urgency <= 1 and 0 <= helpability <= 1):
        raise ValueError("invalid fixture confidence")
    snapshot = project(events, subject=subject, scope=scope, now=now)
    known = tuple(b for b in snapshot.beliefs if b.status == "known"
                  and b.value is not None and b.evidence_refs
                  and set(b.evidence_refs) <= allowed)
    goal_record = next((b for b in known if b.key == goal_key), None)
    if goal_record is None:
        return ProposalView(None, Finding("unknown",0.0,(),"no_authorized_explicit_goal"),None,None)
    facts = tuple((b.key,b.value) for b in known if b.key != goal_key)
    refs = tuple(dict.fromkeys(ref for b in known for ref in b.evidence_refs))
    case = Case(scope,facts,goal_record.value,refs)
    admitted=tuple(e for e in episodes if e.ref in allowed and e.scope == scope)
    if engine == "partition":
        from ..care_c021 import partition
        model=partition.train(admitted,scope)
        finding=partition.predict(model,case)
    elif engine == "relational":
        model=train(admitted,scope)
        finding=predict(model,case)
    else:
        raise ValueError("unknown research engine")
    # Historical evidence is not passed off as current. The utility gate
    # explicitly receives the separate authoritative current allowset.
    utility_model = train_feedback(tuple(f for f in feedback if f.ref in allowed and f.scope == scope))
    if utility_mode=="exact":
        decision=assess(case,finding,utility_model,allowed_refs=allowed)
    elif utility_mode=="transfer":
        from ..care_c021.utility_generalize import assess_generalized
        decision=assess_generalized(case,finding,utility_model,allowed_refs=allowed)
    elif utility_mode=="masked":
        from ..care_c021.utility_masked import assess_masked
        decision=assess_masked(case,finding,utility_model,allowed_refs=allowed)
    else:
        raise ValueError("unknown utility mode")
    if decision.action != "ask_candidate" or finding.status != "obstacle":
        return ProposalView(case,finding,decision,None)
    supports = tuple(dict.fromkeys((*refs,*finding.refs,*decision.refs)))
    if not set(supports) <= allowed:
        return ProposalView(case,Finding("unknown",0.0,(),"support_no_longer_current"),None,None)
    ident = "care-" + sha256(json.dumps([subject,scope,goal_record.value],
                                      ensure_ascii=False).encode()).hexdigest()[:32]
    # Confidence is a conservative support proxy, not calibrated probability.
    concern = Opportunity(ident, subject, scope, goal_record.value, supports,
                          float(decision.confidence), float(urgency), float(helpability),
                          min(float(finding.score),float(decision.confidence)), now)
    return ProposalView(case,finding,decision,concern)
