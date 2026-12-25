"""Optional C02.4b -> C03/C04 host adapter; isolated synthetic research.

Receipts of world observations, usefulness feedback, executed actions, and
phase proof are separate typed inputs. No action outcome is learned as a world
label or as human benefit. Rebuild from the current admitted view each pulse.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite

from ..care_cp0.world import project
from ..care_c021.contracts import Case, Finding, Episode
from ..care_c021.drift import Receipt
from ..care_c021.drift_revalidation import replay_revalidated
from ..care_c021.partition import Model
from ..care_c021.utility import Decision, Feedback, assess, train_feedback
from .compose import ProposalView
from .contracts import Opportunity
from .pilot import pulse


@dataclass(frozen=True)
class PhaseProof:
    scope: str
    goal: str
    phase: str
    epoch: int
    through: int
    refs: tuple[str, ...]
    basis_refs: tuple[str, ...]


@dataclass(frozen=True)
class UsefulnessReceipt:
    ordinal: int
    feedback: Feedback


@dataclass(frozen=True)
class ActionFeedbackReceipt:
    ordinal: int
    ref: str
    scope: str
    goal: str
    state: str  # terminal C04 execution state, not proof of benefit


def _text(x):
    return type(x) is str and 0 < len(x) <= 160 and bool(x.strip())


def _past(x, cutoff):
    return type(x) is int and 0 <= x < cutoff


def _block(case, reason, *, action="wait", refs=()):
    return ProposalView(case, Finding("unknown",0.0,refs,reason),
                        Decision(action,0.0,refs,reason),None)


def _known_case(events,subject,scope,now,goal_key,allowed,max_age):
    snapshot=project(events,subject=subject,scope=scope,now=now)
    known=tuple(b for b in snapshot.beliefs if b.status=="known" and b.value is not None
                and b.evidence_refs and set(b.evidence_refs)<=allowed)
    goal=next((b for b in known if b.key==goal_key),None)
    if goal is None:
        return None,"no_authorized_explicit_goal"
    conditions=tuple(b for b in known if b.key!=goal_key)
    case=Case(scope,tuple((b.key,b.value) for b in conditions),goal.value,
              tuple(dict.fromkeys(r for b in known for r in b.evidence_refs)))
    if not conditions or any(now-b.observed_at>max_age for b in conditions):
        return case,"stale_or_missing_current_case"
    return case,None


def _admit_world(rows,scope,goal,allowed,cutoff):
    result=[]
    for row in rows:
        if type(row) is not Receipt or type(row.episode) is not Episode:
            raise ValueError("world receipt type")
        ep=row.episode
        if ep.scope!=scope or ep.goal!=goal or ep.ref not in allowed:
            continue
        if not _past(row.ordinal,cutoff):
            raise ValueError("future world receipt")
        result.append(row)
        if len(result)>4096:
            raise ValueError("world capacity")
    return tuple(result)


def _admit_usefulness(rows,scope,goal,allowed,cutoff):
    result=[]
    last=-1
    seen={}
    for row in rows:
        if type(row) is not UsefulnessReceipt or type(row.feedback) is not Feedback:
            raise ValueError("usefulness receipt type")
        fb=row.feedback
        if fb.scope!=scope or fb.goal!=goal or fb.ref not in allowed:
            continue
        if not _past(row.ordinal,cutoff):
            raise ValueError("future usefulness receipt")
        if fb.ref in seen:
            if seen[fb.ref] != fb:
                raise ValueError("conflicting usefulness receipt")
            continue
        if row.ordinal<=last:
            raise ValueError("unordered usefulness receipt")
        seen[fb.ref]=fb
        last=row.ordinal
        result.append(fb)
        if len(result)>4096:
            raise ValueError("usefulness capacity")
    return tuple(result)


def _admit_action(rows,scope,goal,allowed,cutoff):
    refs=[]
    last=-1
    seen={}
    for row in rows:
        if type(row) is not ActionFeedbackReceipt:
            raise ValueError("action receipt type")
        if row.scope!=scope or row.goal!=goal or row.ref not in allowed:
            continue
        if not _text(row.ref) or row.state not in ("succeeded","failed","unknown","declined") or not _past(row.ordinal,cutoff):
            raise ValueError("invalid action receipt")
        if row.ref in seen:
            if seen[row.ref] != row.state:
                raise ValueError("conflicting action receipt")
            continue
        if row.ordinal<=last:
            raise ValueError("unordered action receipt")
        last=row.ordinal
        seen[row.ref]=row.state
        if len(seen)>4096:
            raise ValueError("action capacity")
        # Explicit terminal decline is conservatively vetoed until independent
        # owner authorization. Successful execution conveys no utility vote.
        if row.state=="declined":
            refs.append(row.ref)
    return tuple(refs),frozenset(seen)


def stable_propose(events,seed_receipts,stream_receipts,usefulness_receipts,action_feedback,*,subject,
                   scope,now,goal_key,case_ordinal,phase_proof,allowed_refs,max_case_age,
                   urgency=.4,helpability=.7,utility_mode="exact"):
    """Fresh internal view. No existing Opportunity can bypass this recheck.

    PhaseProof is caller-authenticated metadata, not a new fact authority. Check
    exact replay phase/epoch/cursor, all cited refs in current allowset, and
    retain them in the candidate's provenance. Historical supports are never
    disguised as current case observations.
    """
    case=None
    if (type(allowed_refs) not in (set,frozenset)
            or not all(_text(r) for r in allowed_refs)
            or not _text(subject) or not _text(scope) or not _text(goal_key)
            or type(now) is not int or now<0 or type(case_ordinal) is not int or case_ordinal<1
            or type(max_case_age) is not int or max_case_age<0
            or any(type(x) not in (float,int) or not isfinite(x) or not 0<=x<=1
                   for x in (urgency,helpability))):
        return _block(None,"invalid_stability_request")
    allowed=frozenset(allowed_refs)
    try:
        case,error=_known_case(events,subject,scope,now,goal_key,allowed,max_case_age)
        if error:
            return _block(case,error,action="observe" if case else "wait")
        seed=_admit_world(seed_receipts,scope,case.goal,allowed,case_ordinal)
        stream=_admit_world(stream_receipts,scope,case.goal,allowed,case_ordinal)
        usefulness=_admit_usefulness(usefulness_receipts,scope,case.goal,allowed,case_ordinal)
        action_declines,action_refs=_admit_action(action_feedback,scope,case.goal,allowed,case_ordinal)
        # No ref can be reinterpreted as both a world settlement and
        # usefulness receipt; action execution IDs likewise cannot masquerade
        # as usefulness evidence. Reject a shared authorized receipt identity.
        basis_refs=tuple(dict.fromkeys(r.episode.ref for r in (*seed,*stream)))
        world_refs=set(basis_refs)
        utility_refs={r.ref for r in usefulness}
        if (world_refs & utility_refs or world_refs & action_refs or utility_refs & action_refs
                or set(case.evidence_refs) & (world_refs | utility_refs | action_refs)):
            return _block(case,"ambiguous_receipt_role")
        if action_declines:
            return _block(case,"explicit_action_refusal",refs=action_declines)
        state=replay_revalidated(scope,case.goal,seed,stream,allowed_refs=allowed)
        if (type(phase_proof) is not PhaseProof or phase_proof.scope!=scope
                or phase_proof.goal!=case.goal or phase_proof.phase!=state.phase
                or phase_proof.epoch!=state.epoch or phase_proof.through!=state.cursor
                or phase_proof.basis_refs!=basis_refs
                or type(phase_proof.refs) is not tuple or not phase_proof.refs
                or not set(phase_proof.refs)<=allowed
                or not all(_text(r) for r in phase_proof.refs)
                or set(phase_proof.refs) & (set(case.evidence_refs)|world_refs|utility_refs|action_refs)):
            return _block(case,"missing_or_stale_phase_proof",action="observe")
        if state.phase!="ACTIVE":
            return _block(case,"belief_"+state.phase.casefold(),action="observe",refs=phase_proof.refs)
        if not isinstance(state.model,Model) or not any(g.goal==case.goal and g.status=="fitted" for g in state.model.goals):
            return _block(case,"belief_unfitted",action="observe",refs=phase_proof.refs)
        finding=state.predict(case)
        if not set(finding.refs)<=allowed:
            return _block(case,"withdrawn_prediction_support",action="observe")
        finding=Finding(finding.status,finding.score,
                        tuple(dict.fromkeys((*finding.refs,*phase_proof.refs,*basis_refs))),finding.reason)
        # Exact or already separate generalized utility; world outcomes never
        # enter this model and mere action success supplies no label.
        model=train_feedback(usefulness)
        if utility_mode=="exact":
            decision=assess(case,finding,model,allowed_refs=allowed)
        elif utility_mode=="transfer":
            from ..care_c021.utility_generalize import assess_generalized
            decision=assess_generalized(case,finding,model,allowed_refs=allowed)
        else:
            return _block(case,"invalid_utility_mode")
        if decision.action!="ask_candidate" or finding.status!="obstacle":
            return ProposalView(case,finding,decision,None)
        refs=tuple(dict.fromkeys((*case.evidence_refs,*finding.refs,*decision.refs)))
        if not set(refs)<=allowed or len(refs)>128:
            return _block(case,"support_no_longer_current_or_capacity",action="observe")
        ident="care-"+sha256(json.dumps([subject,scope,case.goal],ensure_ascii=False).encode()).hexdigest()[:32]
        opportunity=Opportunity(ident,subject,scope,case.goal,refs,float(decision.confidence),
                                float(urgency),float(helpability),min(float(finding.score),float(decision.confidence)),now)
        return ProposalView(case,finding,decision,opportunity)
    except (ValueError,TypeError,AttributeError):
        return _block(case,"invalid_authorized_stream",action="observe")


def guarded_pulse(events,seed_receipts,stream_receipts,usefulness_receipts,action_feedback,affordances,
                  concern_events,action_events,authority,fixture,*,now,subject,goal_key,case_ordinal,
                  phase_proof,max_case_age,utility_mode="exact",other_candidates=()):
    """Only positive fresh stability view can reach the original fixture path.

    Existing unresolved concern events cannot trigger a blocked goal through
    this wrapper. Other host processing is independent; this is not a global
    stop. Exact same original Authority reaches pilot; no permissions added.
    """
    view=stable_propose(events,seed_receipts,stream_receipts,usefulness_receipts,action_feedback,
                       subject=subject,scope=authority.scope,now=now,goal_key=goal_key,
                       case_ordinal=case_ordinal,phase_proof=phase_proof,
                       allowed_refs=authority.refs,max_case_age=max_case_age,utility_mode=utility_mode)
    if view.opportunity is None:
        return view,None,None
    board,result=pulse(view.opportunity,affordances,concern_events,action_events,authority,
                       fixture,now=now,other_candidates=other_candidates)
    return view,board,result
