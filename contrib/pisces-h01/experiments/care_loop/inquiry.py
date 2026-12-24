"""Bounded necessary-information inquiry driven by learned discriminators.

The synthetic policy never sees the answer or evaluator goal check. An
explicit long-term goal is required, not a current request. Utility prior is
separate: information can distinguish outcomes yet be unhelpful to ask about.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from ..care_cp0.world import project
from ..care_cp0.contracts import Observation
from ..care_c021 import partition
from ..care_c021.contracts import Case, Finding
from ..care_c021.utility import train_feedback, assess
from .contracts import Opportunity
from .pilot import Affordance

@dataclass(frozen=True)
class Inquiry:
    case: Case
    discriminator: object
    opportunity: Opportunity
    offer: Affordance

def propose_inquiry(events,episodes,feedback,*,subject,scope,now,goal_key,allowed_refs,strategy="historical",utility_mode="exact"):
    allowed=frozenset(allowed_refs)
    view=project(events,subject=subject,scope=scope,now=now)
    available=tuple(b for b in view.beliefs if b.evidence_refs and set(b.evidence_refs)<=allowed)
    known=tuple(b for b in available if b.status=="known" and b.value is not None)
    goal=next((b for b in known if b.key==goal_key),None)
    if goal is None:
        return None
    facts=tuple((b.key,b.value) for b in known if b.key!=goal_key)
    current_refs=tuple(dict.fromkeys(r for b in available for r in b.evidence_refs))
    case=Case(scope,facts,goal.value,current_refs)
    model=partition.train(tuple(e for e in episodes if e.ref in allowed and e.scope==scope),scope)
    if partition.predict(model,case).reason!="missing_required_input":
        return None
    if strategy=="historical":
        discriminators=partition.missing_discriminators(model,case)
    elif strategy=="counterfactual":
        from ..care_c021.counterfactual import propose as counterfactual
        discriminators=counterfactual(model,case)
    elif strategy=="hybrid":
        from ..care_c021.counterfactual_hybrid import propose as hybrid
        discriminators=hybrid(model,case)
    else:
        raise ValueError("unknown inquiry strategy")
    for d in discriminators:
        if not set(d.evidence_refs)<=allowed:
            continue
        # This obstacle is inability to determine which of two learned
        # incompatible predictions applies, not the real-world outcome.
        barrier=Finding("obstacle",0.5,d.evidence_refs,
                        "decision_blocking_"+getattr(d,"kind","historical")+"_unknown")
        util=train_feedback(tuple(f for f in feedback if f.ref in allowed and f.scope==scope))
        if utility_mode=="exact":
            decision=assess(case,barrier,util,allowed_refs=allowed)
        elif utility_mode=="transfer":
            from ..care_c021.utility_generalize import assess_generalized
            decision=assess_generalized(case,barrier,util,allowed_refs=allowed)
        elif utility_mode=="masked":
            from ..care_c021.utility_masked import assess_masked
            decision=assess_masked(case,barrier,util,allowed_refs=allowed)
        else:
            raise ValueError("unknown utility mode")
        if decision.action!="ask_candidate":
            continue
        ident="care-"+sha256(json.dumps([subject,scope,goal.value],ensure_ascii=False).encode()).hexdigest()[:32]
        refs=tuple(dict.fromkeys((*current_refs,*d.evidence_refs,*decision.refs)))
        if not set(refs)<=allowed:
            continue
        concern=Opportunity(ident,subject,scope,goal.value,refs,
                            decision.confidence,.4,.7,min(barrier.score,decision.confidence),now)
        key="q-"+sha256(d.key.encode()).hexdigest()[:24]
        question="Could you clarify the current value of "+d.key+"?"
        offer=Affordance(goal.value,"ask_user",(("key",key),("question",question),
                         ("channel","synthetic_inbox")),"verified answer",.5)
        return Inquiry(case,d,concern,offer)
    return None

def consume_synthetic_answer(inquiry,result,fixture,*,subject,scope,at,allowed_action_ids):
    """Consume independently verified mock user response, once by receipt ID.

    This reads only the actual message effect of the admitted successful action,
    not a hidden goal or response table. Ref is stable for replay idempotence.
    The host owns the sole synthetic observation stream and must admit the ref.
    """
    if (result is None or not result.verified or result.state!="succeeded"
        or result.action_id not in allowed_action_ids or inquiry.case.scope!=scope):
        return None
    messages=[m for m in fixture.messages if m.action_id==result.action_id]
    if len(messages)!=1 or messages[0].declined or messages[0].response is None:
        return None
    if messages[0].key!=dict(inquiry.offer.args)["key"]:
        return None
    ref="answer-"+result.action_id
    return Observation(ref,subject,scope,at,inquiry.discriminator.key,
                       messages[0].response,source="user")
