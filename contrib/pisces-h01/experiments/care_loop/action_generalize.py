"""C04.2 conservative typed action generalization; isolated research only.

Reuses C04.1 authorization/refusal gates and frozen C02.2 validated
complementary partitions over *matched* historical context/action outcomes.
The learned label is BENEFICIAL, not the obstacle target of C02.2. No external
calls, hidden verifier, action payload semantics, or actual dispatch.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable
from .action_choice import (ActionFeedback, AffordanceLike, Choice, normalize_context,
                            select_action, _finite)
from .intervention import Authority
from ..care_c021.contracts import Case, Episode
from ..care_c021 import partition


_RESULT_REF_CAP = 128  # C03 current concern evidence-reference cap


def select_generalized_action(affordances: Iterable[AffordanceLike],
                              feedback: Iterable[ActionFeedback], *,
                              authority: Authority, goal: str | None,
                              context: tuple[tuple[str,str], ...],
                              evidence_refs: Iterable[str], allowed_feedback_refs: Iterable[str],
                              now: int, utility_verified: bool=False,
                              remaining_budget: float | None=None,
                              remaining_questions: int | None=None,
                              max_age: int=30, min_cell_support: int=2,
                              cost_weight: float=.2) -> Choice:
    """Pure selection; no mutation, durable ledger or action authority.

    Train each eligible operation on the intersection of distinct observable
    context signatures with settled verified Boolean outcomes for every
    eligible op. Equal context opportunities, not an observational causal
    guarantee. Fit/predict existing C02.2 per-operator models; True/obstacle
    means BENEFICIAL here, False/clear NONBENEFICIAL. An unknown operation is
    not a comparable negative; conservatively abstain on any such alternative.
    Caller rechecks execution in C04, not implied by Choice.
    """
    options=tuple(affordances)
    rows=tuple(feedback)
    current=tuple(evidence_refs)
    allowed=frozenset(allowed_feedback_refs)
    def wait(reason, refs=(), score=None):
        r=tuple(sorted(set(refs)))
        return Choice(None,"wait",score,r if len(r)<=_RESULT_REF_CAP else (),reason)
    if (type(min_cell_support) is not int or min_cell_support < partition.MIN_CELL
        or not _finite(cost_weight) or cost_weight < 0):
        return wait("invalid_generalization_parameters")

    # Same gates as frozen C04.1 baselines. This uses no prior quality score;
    # first is only the permission/filter operation, never the chosen action.
    gate=dict(authority=authority,goal=goal,context=context,evidence_refs=current,
              allowed_feedback_refs=allowed,now=now,utility_verified=utility_verified,
              remaining_budget=remaining_budget,remaining_questions=remaining_questions,
              max_age=max_age,mode="first")
    common=select_action(options,rows,**gate)
    if common.status!="select":
        return common
    indices=[i for i,a in enumerate(options) if
             select_action((a,),rows,**gate).status=="select"]
    if not indices:
        return wait("no_permitted_affordance")
    eligible_ops=frozenset(options[i].operation for i in indices)
    ctx=normalize_context(context)
    if not ctx:
        return wait("no_visible_context",current)

    # First() already validated/refused all admitted prior rows. Filter the
    # same strict time/provenance boundaries plus verified utility labels.
    # Contradictory histories for a concrete signature remain separate refs;
    # partition.train handles conflict, not majority coercion.
    groups=defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if (r.scope!=authority.scope or r.goal!=goal or r.operation not in eligible_ops
            or r.ref not in allowed or r.at>=now or not r.verified or r.declined
            or r.beneficial is None or now-r.at>max_age
            or (r.valid_until is not None and now>=r.valid_until)):
            continue
        signature=normalize_context(r.context)
        groups[r.operation][signature][r.ref]=r.beneficial
    matched=set.intersection(*(set(groups[op]) for op in eligible_ops))
    if not matched:
        return wait("no_matched_verified_operation_contexts",current)
    if len(matched)>512:  # frozen C02.2 signature cap; don't truncate/rank
        return wait("matched_context_capacity",current)

    expected_support_score=min_cell_support/(min_cell_support+partition.MIN_CELL)
    findings={}
    cited=set(current)
    for op in sorted(eligible_ops):
        episodes=tuple(Episode(ref,authority.scope,signature,goal,outcome)
                       for signature in sorted(matched)
                       for ref,outcome in sorted(groups[op][signature].items()))
        try:
            model=partition.train(episodes,authority.scope)
            finding=partition.predict(model,Case(authority.scope,ctx,goal,tuple(sorted(set(current)))))
        except (ValueError,TypeError,OverflowError):
            return wait("invalid_partition_input",current)
        if finding.status not in ("obstacle","clear") or finding.score < expected_support_score:
            return wait("unknown_operation_prediction:"+op+":"+finding.reason,(*current,*finding.refs))
        if not set(finding.refs)<=allowed|set(current):
            return wait("unauthorized_partition_support",current)
        findings[op]=finding
        cited.update(finding.refs)
    if len(cited)>_RESULT_REF_CAP:
        return wait("partition_provenance_capacity",current)

    scores=[]
    for op,f in findings.items():
        if f.status!="obstacle":  # clear means known nonbeneficial in this task
            continue
        variants=[i for i in indices if options[i].operation==op]
        score=f.score-cost_weight*options[variants[0]].cost
        if score>0:
            scores.append((score,op,variants))
    if not scores:
        return wait("no_predicted_beneficial_operation",cited)
    scores.sort(key=lambda x:(-x[0],x[1]))
    score,op,variants=scores[0]
    if len(scores)>1 and math.isclose(score,scores[1][0],abs_tol=1e-12,rel_tol=0):
        return wait("equal_score_abstain",cited,score)
    try:
        payloads={tuple(sorted(options[i].args)) for i in variants}
    except (TypeError,ValueError):
        return wait("invalid_affordance_variant",cited,score)
    if len(payloads)!=1:
        return wait("indistinguishable_operation_variants",cited,score)
    return Choice(variants[0],"select",score,tuple(sorted(cited)),
                  "validated_matched_context_partitions")
