"""C04.1 link learned operation choice to the existing C03/C04 pilot.

No second scheduler: choice is pure, then the same native workspace/pulse is
used. Historical choice support is authorized separately and carried as
historical provenance with the concern, never inserted into current facts.
"""
from dataclasses import replace
from .action_choice import select_action
from .pilot import pulse

def choose_pulse(opportunity, affordances, feedback, context, concern_events, action_events,
                authority,fixture,*,now,mode="learned",other_candidates=()):
    if opportunity is None:
        board,result=pulse(None,(),concern_events,action_events,authority,fixture,now=now,
                           other_candidates=other_candidates)
        return None,board,result
    accepted=tuple(e for e in action_events if e.kind=="accepted" and e.scope==authority.scope)
    remaining=max(0.0,authority.budget-sum(e.cost for e in accepted))
    left=max(0,authority.question_cap-sum(e.operation=="ask_user" for e in accepted))
    offers=tuple(affordances)
    params=dict(authority=authority,goal=opportunity.goal,context=context,
                evidence_refs=opportunity.refs,allowed_feedback_refs=authority.refs,
                now=now,remaining_budget=remaining,remaining_questions=left,
                utility_verified=opportunity.confidence>0)
    if mode=="generalized":
        from .action_generalize import select_generalized_action
        choice=select_generalized_action(offers,feedback,**params)
    else:
        choice=select_action(offers,feedback,mode=mode,**params)
    if choice.status!="select" or choice.index is None:
        board,result=pulse(opportunity,(),concern_events,action_events,authority,fixture,
                           now=now,other_candidates=other_candidates)
        return choice,board,result
    refs=tuple(dict.fromkeys((*opportunity.refs,*choice.refs)))
    if not set(refs)<=authority.refs:
        raise ValueError("operation choice cited unauthorized evidence")
    enriched=replace(opportunity,refs=refs)
    board,result=pulse(enriched,(offers[choice.index],),concern_events,action_events,
                       authority,fixture,now=now,other_candidates=other_candidates)
    return choice,board,result
