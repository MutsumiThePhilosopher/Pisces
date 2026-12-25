"""C03b internal inferred consideration candidates; NOT user goals or permission."""
from collections import defaultdict
from dataclasses import dataclass

from ..care_c021.contracts import Case,Episode
from ..care_c021 import partition
from .action_choice import ActionFeedback,normalize_context,_tick

MAX_REFS=128


@dataclass(frozen=True)
class ConsiderationGrant:
    scope: str
    goal_classes: frozenset[str]
    refs: tuple[str,...]
    declined_classes: frozenset[str] = frozenset()


@dataclass(frozen=True)
class InferredConcern:
    scope: str
    goal_class: str
    inferred: bool
    evidence_refs: tuple[str,...]
    uncertainty: float
    reason: str


@dataclass(frozen=True)
class Inference:
    candidate: InferredConcern | None
    reason: str
    refs: tuple[str,...]


def _label(x):
    return type(x) is str and 0<len(x)<=160 and bool(x.strip())


def _valid_refs(refs):
    return type(refs) is tuple and 0<len(refs)<=MAX_REFS and all(_label(r) for r in refs) and len(set(refs))==len(refs)


def propose_inferred(case: Case, feedback, *, grant: ConsiderationGrant, allowed_refs, now,
                     mode="learned", max_age=30) -> Inference:
    """No current explicit goal. Compare historically observed *benefit* classes.

    Caller admits verified prior actual feedback (not successful tool status)
    and authorized current context. This is not C02 world-obstacle training:
    temporary Episode labels are benefit/nonbenefit only. No actions/authority
    expansion, no stored user commitment. Exact context evidence wins over
    transfer when present; any unresolved alternative blocks selection.
    """
    def abstain(reason,refs=()):
        rr=tuple(dict.fromkeys(refs))
        return Inference(None,reason,rr if len(rr)<=MAX_REFS else ())
    if (type(case) is not Case or type(grant) is not ConsiderationGrant or mode not in {
            "none","most_frequent","exact","learned"}
            or not _tick(now) or not _tick(max_age)
            or not _label(case.scope) or grant.scope!=case.scope
            or type(allowed_refs) not in (set,frozenset)
            or not all(_label(r) for r in allowed_refs)
            or not _valid_refs(case.evidence_refs) or not _valid_refs(grant.refs)
            or not set(case.evidence_refs)<=allowed_refs or not set(grant.refs)<=allowed_refs
            or set(case.evidence_refs)&set(grant.refs)
            or type(grant.goal_classes) is not frozenset or not grant.goal_classes
            or not all(_label(c) for c in grant.goal_classes)
            or type(grant.declined_classes) is not frozenset
            or not all(_label(c) for c in grant.declined_classes)):
        return abstain("invalid_consideration_authority")
    current=tuple(dict.fromkeys((*case.evidence_refs,*grant.refs)))
    if case.goal is not None:
        return abstain("explicit_goal_present_no_inference",current)
    if mode=="none":
        return abstain("no_inference_baseline",current)
    try:
        ctx=normalize_context(case.facts)
    except ValueError:
        return abstain("invalid_context",current)
    if not ctx:
        return abstain("no_visible_context",current)
    rows={}
    declined=set(grant.declined_classes)
    refusal_refs=[]
    for i,r in enumerate(feedback):
        if i>=8192:
            return abstain("feedback_capacity",current)
        if type(r) is not ActionFeedback:
            return abstain("invalid_feedback_type",current)
        if r.scope!=case.scope:
            continue
        if not _label(r.ref) or not _label(r.goal):
            return abstain("invalid_feedback_record",current)
        if r.goal not in grant.goal_classes or r.ref not in allowed_refs:
            continue
        if (not _tick(r.at)
                or type(r.declined) is not bool or type(r.verified) is not bool
                or (r.beneficial is not None and type(r.beneficial) is not bool)
                or (r.valid_until is not None and (not _tick(r.valid_until) or r.valid_until<=r.at))):
            return abstain("invalid_feedback_record",current)
        if r.at>=now:
            continue
        try:
            sig=normalize_context(r.context)
        except ValueError:
            return abstain("invalid_feedback_context",current)
        if r.verified and r.ref in current:
            return abstain("historical_current_ref_overlap",current)
        normalized=ActionFeedback(r.ref,r.scope,r.goal,sig,r.operation,r.beneficial,
                                  r.at,r.verified,r.declined,r.valid_until)
        if r.ref in rows and rows[r.ref]!=normalized:
            return abstain("conflicting_feedback_ref",current)
        rows[r.ref]=normalized
        if r.verified and r.declined:
            declined.add(r.goal)
            refusal_refs.append(r.ref)

    grouped=defaultdict(lambda:defaultdict(dict))
    for r in rows.values():
        if (r.goal in declined or not r.verified or r.beneficial is None or
                now-r.at>max_age or (r.valid_until is not None and now>=r.valid_until)):
            continue
        grouped[r.goal][r.context][r.ref]=r.beneficial
    classes=tuple(sorted(c for c in grouped if grouped[c]))
    if len(classes)<2:
        return abstain("insufficient_comparable_observed_classes",(*current,*refusal_refs))
    matched=set.intersection(*(set(grouped[c]) for c in classes))
    if not matched or len(matched)>512:
        return abstain("no_bounded_matched_benefit_contexts",current)

    def emit(goal,strength,reason,refs):
        refs=tuple(dict.fromkeys((*current,*refusal_refs,*refs)))
        if not set(refs)<=allowed_refs or len(refs)>MAX_REFS:
            return abstain("withdrawn_or_oversize_proof",current)
        # Finite support remains uncertain even after a positive fit. A class
        # proposal is not proof of best actual action or a user goal.
        return Inference(InferredConcern(case.scope,goal,True,refs,1.-min(.99,strength),reason),
                         reason,refs)

    # Preserve direct exact-context contradictions or sparse observation, even
    # when an otherwise attractive learned partition would predict benefit.
    has_exact=any(ctx in grouped[c] for c in classes)
    if mode=="exact" or (mode=="learned" and has_exact):
        refsets=[]
        positive=[]
        strengths=[]
        for goal in classes:
            data=grouped[goal].get(ctx,{})
            refsets.extend(data)
            labels=set(data.values())
            if len(data)<2 or len(labels)!=1:
                return abstain("exact_context_sparse_or_conflicting",(*current,*refsets))
            if labels=={True}:
                positive.append(goal)
                strengths.append(len(data)/(len(data)+2))
        if len(positive)!=1:
            return abstain("ambiguous_or_no_beneficial_class",(*current,*refsets))
        return emit(positive[0],strengths[0],"exact_verified_benefit_candidate",refsets)

    if mode=="most_frequent":
        # Matched distinct configuration votes, not weighted by repeated
        # receipt count. A conflicting context is not a beneficial vote.
        counts={g:sum(set(grouped[g][sig].values())=={True} for sig in matched) for g in classes}
        top=max(counts.values())
        winners=[g for g,n in counts.items() if n==top and n>0]
        if len(winners)!=1:
            return abstain("frequency_tie_or_no_positive",current)
        support=[r for g in classes for sig in sorted(matched) for r in sorted(grouped[g][sig])]
        return emit(winners[0],top/(len(matched)+2),"most_frequent_matched_benefit",support)

    supports=[]
    positive=[]
    scores=[]
    for goal in classes:
        samples=tuple(Episode(ref,case.scope,sig,goal,outcome)
                      for sig in sorted(matched)
                      for ref,outcome in sorted(grouped[goal][sig].items()))
        try:
            fitted=partition.train(samples,case.scope)
            finding=partition.predict(fitted,Case(case.scope,ctx,goal,case.evidence_refs))
        except (ValueError,TypeError,OverflowError):
            return abstain("invalid_benefit_partition",current)
        if not set(finding.refs)<=allowed_refs or finding.status not in {"clear","obstacle"} or finding.score<=0:
            return abstain("unresolved_class_"+finding.reason,(*current,*finding.refs))
        # Full training witness basis in addition to result cell witness;
        # fit/validation dependencies cannot be detached from the proposal.
        supports.extend(r.ref for r in samples)
        supports.extend(finding.refs)
        scores.append(finding.score)
        if finding.status=="obstacle":  # True BENEFIT in this local use only
            positive.append(goal)
    if len(positive)!=1:
        return abstain("ambiguous_or_no_beneficial_class",(*current,*supports))
    return emit(positive[0],min(scores),"validated_matched_class_benefit_candidate",supports)
