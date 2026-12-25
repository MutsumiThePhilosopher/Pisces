"""Choose a lower-interruption synthetic information source before asking.

No arbitrary data access. The caller provides a separately authorized public
capability map (no data values). The learned inquiry still determines the
necessary missing field; the actual value is read from the fixture only by the
existing C04 permission and verification path. User question is an alternative.
"""
from dataclasses import dataclass
from .pilot import Affordance
from ..care_cp0.contracts import Observation

@dataclass(frozen=True)
class InfoSource:
    field: str
    scope: str
    key: str
    source_ref: str

def acquisition_offers(inquiry,sources,authority,*,now):
    # Raw capability offers are never automatically trusted from chat text.
    if inquiry.case.scope!=authority.scope or inquiry.opportunity.goal not in authority.goals:
        return ()
    if inquiry.opportunity.goal in authority.declined_goals:
        return ()
    if not set(inquiry.opportunity.refs)<=authority.refs:
        return ()
    if "check_info" in authority.operations:
        available=[s for s in sources if s.field==inquiry.discriminator.key
                   and s.scope==authority.scope and s.source_ref in authority.refs]
        # Multiple unranked contradictory sources would need a choice rule;
        # current conservative version only uses one unique explicit source.
        if len({(s.key,s.source_ref) for s in available})==1:
            s=available[0]
            return (Affordance(inquiry.opportunity.goal,"check_info",(("key",s.key),),
                              "verified field observation",.5,True),)
    if ("ask_user" in authority.operations and "synthetic_inbox" in authority.channels
            and now>=authority.quiet_until and authority.question_cap>0):
        return (inquiry.offer,)
    return ()

def consume_info(inquiry,offer,result,fixture,*,subject,scope,at,allowed_action_ids):
    if (result is None or result.state!="succeeded" or not result.verified
        or result.action_id not in allowed_action_ids or inquiry.case.scope!=scope
        or offer.operation!="check_info" or not offer.continuation):
        return None
    effects=[e for e in fixture.effects if e.action_id==result.action_id
             and e.operation=="check_info" and e.key==dict(offer.args)["key"]]
    if len(effects)!=1 or effects[0].content is None:
        return None
    return Observation("info-"+result.action_id,subject,scope,at,inquiry.discriminator.key,
                       effects[0].content,source="tool")
