"""Isolated integrated prototype path for already-admitted evidence and affordances.

No scheduler daemon or live gateway. The host owns both temporary event lists
and evaluation. Caller-provided affordances are public fixture actions rather
than evaluator answers; free generation of real actions remains untested.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from .contracts import ConcernEvent, Candidate
from .concerns import reduce, select_concerns
from .intervention import execute

@dataclass(frozen=True)
class Affordance:
    goal: str
    operation: str
    args: tuple[tuple[str,str], ...]
    expected: str
    cost: float
    continuation: bool = False

def _id(*parts):
    return sha256(json.dumps(parts,sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:32]

def pulse(opportunity, affordances, concern_events, action_events, authority, fixture,
          *, now, other_candidates=(), wait_age=None, lane_age=None, slots=1, board_selector=None):
    """One host-mediated deliberation cycle on the real native selector.

    An opportunity was produced by a previous evidence/utility decision, not
    a direct task command. Authority is independent. Offers are public action
    descriptions; the policy never reads Fixture goals or hidden evaluation.
    """
    scope=authority.scope; allowed=authority.refs
    if opportunity is not None and opportunity.scope == scope and set(opportunity.refs)<=allowed:
        ref="obs-"+_id(opportunity.id, opportunity.refs, opportunity.observed_at)
        if not any(e.ref==ref for e in concern_events):
            concern_events.append(ConcernEvent(ref,now,scope,"observe",opportunity))
    concerns=reduce(concern_events,scope,now,allowed)
    selector=board_selector if board_selector is not None else select_concerns
    board=selector(concerns,allowed_refs=allowed,other_candidates=other_candidates,
                          wait_age=wait_age,lane_age=lane_age,slots=slots,bytes_budget=4096)
    elected=[c for c in concerns if board["decisions"].get("care:"+c.id)=="selected"]
    if not elected:
        return board,None
    c=elected[0]
    # A dormant concern stays in the event stream; current authorization and
    # explicit public affordance are required before any fixture effect.
    options=tuple(a for a in affordances if a.goal==c.goal
                  and a.operation in authority.operations and a.operation!="wait"
                  and a.cost>=0)
    if not options:
        return board,None
    a=min(options,key=lambda row:(row.cost,row.operation,row.args))
    action_id="act-"+_id(c.id,a.operation,a.args)
    actref="activate-"+action_id
    if not any(e.ref==actref for e in concern_events):
        concern_events.append(ConcernEvent(actref,now,scope,"activate",target=c.id))
    current=next((x for x in reduce(concern_events,scope,now,allowed) if x.id==c.id),None)
    if current is None or current.state!="active":
        return board,None
    candidate=Candidate(action_id,c.id,scope,c.goal,c.refs,a.operation,a.args,a.expected,a.cost,now+1)
    result=execute(candidate,current,authority,fixture,action_events,now=now,
                   utility_verified=opportunity is not None and opportunity.id==c.id and
                   set(c.refs)<=set(opportunity.refs))
    if result.state in ("succeeded","failed","unknown","declined") and not result.replayed:
        attempt="attempt-"+action_id
        if not any(e.ref==attempt for e in concern_events):
            concern_events.append(ConcernEvent(attempt,now,scope,"attempt",target=c.id))
            outcome={"succeeded":("helpful" if a.operation=="ask_user" or a.continuation else "resolved"),"failed":"failed","unknown":"unknown",
                     "declined":"declined"}[result.state]
            concern_events.append(ConcernEvent("feedback-"+action_id,now,scope,
                               "feedback",target=c.id,outcome=outcome))
    elif result.state in ("denied","wait"):
        # Local inability to act does not globally stop the runtime; allow
        # other processing. Quiet/refusal are not a claim of successful aid.
        concern_events.append(ConcernEvent("defer-"+_id(action_id,now),now,scope,
                              "dormant",target=c.id))
    return board,result
