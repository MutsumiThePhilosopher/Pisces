"""Conservative typed utility transfer, preserving exact-context refusal."""
from .contracts import Episode, Finding, Case
from .utility import assess, Decision
from . import partition

def assess_generalized(case: Case, finding: Finding, model, *, allowed_refs):
    admitted=frozenset(allowed_refs)
    base=assess(case,finding,model,allowed_refs=admitted)
    if base.reason!="benefit_unobserved_or_sparse":
        return base
    if case.goal is None or finding.status!="obstacle" or finding.score<=0:
        return base
    ctx=tuple(sorted(case.facts))
    prior=tuple(r for r in model.rows if r.scope==case.scope and r.goal==case.goal and r.ref in admitted)
    # No extrapolation over contradictory/sparse actual evidence for THIS
    # context. Preserve existing refusal semantics unconditionally.
    if any(r.declined for r in prior) or any(r.context==ctx and r.beneficial is not None for r in prior):
        return base
    samples=tuple(Episode(r.ref,r.scope,r.context,r.goal,r.beneficial)
                  for r in prior if r.beneficial is not None)
    try:
        fitted=partition.train(samples,case.scope)
        predicted=partition.predict(fitted,case)
    except ValueError:
        return Decision("observe",0.,base.refs,"utility_transfer_invalid_or_capacity")
    supports=tuple(dict.fromkeys((*base.refs,*finding.refs,*predicted.refs)))
    if not set(supports)<=admitted:
        return Decision("observe",0.,base.refs,"utility_transfer_support_withdrawn")
    if predicted.status=="obstacle":
        # True historical feedback maps to partition's True/obstacle label;
        # it is benefit, not a second claim that a world obstacle exists.
        strength=min(finding.score,predicted.score)
        if strength>0:
            return Decision("ask_candidate",strength,supports,"validated_typed_benefit_transfer")
    elif predicted.status=="clear":
        return Decision("wait",min(finding.score,predicted.score),supports,"validated_typed_nonbenefit_transfer")
    return Decision("observe",0.,supports,"utility_transfer_uncertain")
