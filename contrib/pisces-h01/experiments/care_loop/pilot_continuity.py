"""L2 isolated host-side concern admission, separate world/support provenance.

Uses the real C03 pure selector/reducer and unchanged C04 action gate. Admission
records contain scheduling references and an Opportunity, not primary facts.
This module neither grants authority nor creates a formal runtime/daemon.
"""
from dataclasses import dataclass
from .contracts import Candidate, ConcernEvent, Opportunity
from .concerns import reduce, select_concerns
from .intervention import (_COST, _arguments, _digest, _finite, _journal_state, execute)
from .pilot import Affordance, _id


@dataclass(frozen=True)
class Admission:
    ref: str
    at: int
    opportunity: Opportunity
    world_refs: tuple[str, ...]
    effect_key: str


@dataclass(frozen=True)
class Decision:
    admission: Admission | None
    offer: Affordance | None
    reason: str


def _no(reason):
    return Decision(None,None,reason)


def _candidate(op, offer, now):
    return Candidate("act-"+_id(op.id,offer.operation,offer.args),op.id,op.scope,op.goal,
                     op.refs,offer.operation,offer.args,offer.expected,offer.cost,now+1)


def _feasible(op, offers, world_refs, authority, actions, now):
    if op is None:
        return None,None,"no_current_opportunity"
    if (op.scope!=authority.scope or op.goal not in authority.goals
            or op.goal in authority.declined_goals):
        return None,None,"scope_goal_not_authorized"
    if (not world_refs or len(set(world_refs))!=len(world_refs)
            or not set(world_refs)<=set(op.refs) or not set(op.refs)<=authority.refs):
        return None,None,"world_or_proof_not_current"
    if not (_finite(op.value) and _finite(op.confidence) and op.value>0 and op.confidence>0):
        return None,None,"utility_not_verified"
    try:
        records,effects,charged,asked,declined,unresolved,last=_journal_state(actions)
    except (ValueError,TypeError,OverflowError):
        return None,None,"malformed_action_journal"
    if now<last:
        return None,None,"time_regression"
    identity=(op.scope,op.goal)
    if identity in declined:
        return None,None,"goal_declined"
    if identity in unresolved:
        return None,None,"goal_unresolved_quarantine"
    feasible=[];reasons=set()
    for offer in offers:
        if (type(offer) is not Affordance or offer.goal!=op.goal or offer.operation not in authority.operations
                or offer.operation not in _COST or offer.operation=="wait"
                or not _finite(offer.cost) or offer.cost!=_COST[offer.operation]):
            reasons.add("no_authorized_offer");continue
        candidate=_candidate(op,offer,now)
        args=_arguments(candidate)
        if args is None:
            reasons.add("invalid_offer_arguments");continue
        effect=_digest((op.scope,offer.operation,args["key"]))
        if candidate.id in records or effect in effects:
            reasons.add("terminal_or_accepted_effect");continue
        if (not _finite(authority.budget) or authority.budget<0
                or charged.get(op.scope,0)+offer.cost>authority.budget+1e-9):
            reasons.add("budget_exhausted");continue
        if offer.operation=="ask_user":
            if args["channel"] not in authority.channels:
                reasons.add("channel_not_authorized");continue
            if (type(authority.quiet_until) is not int or now<authority.quiet_until):
                reasons.add("quiet_period");continue
            if type(authority.question_cap) is not int or asked.get(op.scope,0)>=authority.question_cap:
                reasons.add("question_cap");continue
        feasible.append((offer,effect))
    if not feasible:
        return None,None,sorted(reasons)[0] if reasons else "no_public_offer"
    offer,effect=min(feasible,key=lambda row:(row[0].cost,row[0].operation,row[0].args))
    return offer,effect,"feasible"


def admit(opportunity, offers, world_refs, concerns, actions, admissions, authority, *, now):
    """Read-only action feasibility + append minimal scheduling admission.

    ``world_refs`` must be supplied from the actual current admitted Case, not
    a Finding's historical training/feedback support. All proof refs remain
    checked. A feedback ref never qualifies as newly seen world evidence.
    """
    offer,effect,reason=_feasible(opportunity,offers,world_refs,authority,actions,now)
    if offer is None:
        return _no(reason)
    op=opportunity
    world_refs=tuple(world_refs)
    records=tuple(r for r in admissions if r.opportunity.scope==op.scope and r.opportunity.id==op.id)
    seen={ref for r in records for ref in r.world_refs}
    last=records[-1] if records else None
    novel=bool(set(world_refs)-seen)
    if last is not None and not novel:
        previous=last.opportunity
        if last.effect_key!=effect:
            return _no("changed_target_without_new_world")
        if not set(last.world_refs)<=set(world_refs) or not set(previous.refs)<=set(op.refs):
            return _no("proof_basis_changed_without_new_world")
        current=next((c for c in reduce(concerns,op.scope,now,authority.refs) if c.id==op.id),None)
        if current is None or current.state!="open" or set(current.refs)!=set(previous.refs):
            return _no("no_open_reconsideration_without_new_world")
        return Decision(last,offer,"same_open_world_opportunity")
    # Only an actually new world reference or first explicit goal can create
    # a replacement admission/observe event. Prior feedback alone is not one.
    ref="admit-"+_id(op.id,effect,world_refs,op.refs)
    if any(r.ref==ref for r in admissions):
        return _no("admission_already_seen")
    item=Admission(ref,now,op,world_refs,effect)
    obsref="obs-"+_id(op.id,op.refs,op.observed_at)
    if not any(e.ref==obsref for e in concerns):
        concerns.append(ConcernEvent(obsref,now,op.scope,"observe",op))
    admissions.append(item)
    current=next((c for c in reduce(concerns,op.scope,now,authority.refs) if c.id==op.id),None)
    if current is None or current.state!="open" or set(current.refs)!=set(op.refs):
        return _no("owner_closed_or_no_open_projection")
    return Decision(item,offer,"new_world_opportunity")


def execute_selected(admission, offer, current_op, current_world_refs, concerns, actions,
                    admissions, authority, fixture, *, now, current_offers):
    """Execute only after global election; re-check the scoped board and gate."""
    chosen,effect,reason=_feasible(current_op,(offer,),current_world_refs,authority,actions,now)
    if chosen is None:
        return None,reason
    if offer not in current_offers:
        return None,"selected_offer_no_longer_available"
    op=admission.opportunity
    if (admission not in admissions or effect!=admission.effect_key
            or current_op.id!=op.id or not set(op.refs)<=set(current_op.refs)
            or not set(admission.world_refs)<=set(current_world_refs)):
        return None,"stale_admission_before_effect"
    current=reduce(concerns,op.scope,now,authority.refs)
    board=select_concerns(tuple(c for c in current if c.id==op.id),allowed_refs=authority.refs,
                          slots=1,bytes_budget=4096)
    if board["decisions"].get("care:"+op.id)!="selected":
        return None,"scoped_board_not_selected"
    candidate=_candidate(op,offer,now)
    # New opportunity version, unchanged semantic effect id; gate continues
    # to prevent re-execution of an already accepted action or target.
    actref="activate-admission-"+_id(candidate.id,admission.ref)
    if not any(e.ref==actref for e in concerns):
        concerns.append(ConcernEvent(actref,now,op.scope,"activate",target=op.id))
    active=next((c for c in reduce(concerns,op.scope,now,authority.refs) if c.id==op.id),None)
    if active is None or active.state!="active" or set(active.refs)!=set(op.refs):
        return None,"no_current_active_admission"
    result=execute(candidate,active,authority,fixture,actions,now=now,
                   utility_verified=chosen is not None and current_op.confidence>0 and current_op.value>0
                   and set(active.refs)<=set(current_op.refs))
    if result.state in ("succeeded","failed","unknown","declined") and not result.replayed:
        attempt="attempt-"+candidate.id
        if not any(e.ref==attempt for e in concerns):
            concerns.append(ConcernEvent(attempt,now,op.scope,"attempt",target=op.id))
            outcome={"succeeded":("helpful" if offer.operation=="ask_user" or offer.continuation else "resolved"),
                     "failed":"failed","unknown":"unknown","declined":"declined"}[result.state]
            concerns.append(ConcernEvent("feedback-"+candidate.id,now,op.scope,"feedback",target=op.id,outcome=outcome))
    elif result.state in ("denied","wait"):
        concerns.append(ConcernEvent("defer-admission-"+_id(candidate.id,admission.ref,now),now,
                                     op.scope,"dormant",target=op.id))
    return result,"existing_gate_result"
