"""Missing-aware partition utility; explicit absence is not a guessed value."""
from .contracts import Episode,Case
from .utility import assess,Decision
from . import partition

def _encode(context,universe):
    values=dict(context)
    if len(values)!=len(context) or not set(values)<=set(universe):
        raise ValueError("ambiguous or unseen field scope")
    output=[]
    for i,key in enumerate(universe):
        if key in values:
            value=values[key]
            if type(value) is not str or len(value)>155:raise ValueError("bounded literal")
            output.extend(((f"present{i}","yes"),(f"value{i}","v:"+value)))
        else:
            output.extend(((f"present{i}","no"),(f"value{i}","missing")))
    return tuple(sorted(output))

def assess_masked(case,finding,model,*,allowed_refs):
    allowed=frozenset(allowed_refs)
    base=assess(case,finding,model,allowed_refs=allowed)
    if base.reason!="benefit_unobserved_or_sparse" or finding.status!="obstacle" or finding.score<=0 or case.goal is None:
        return base
    prior=tuple(r for r in model.rows if r.scope==case.scope and r.goal==case.goal and r.ref in allowed)
    ctx=tuple(sorted(case.facts))
    if any(r.declined for r in prior) or any(r.context==ctx and r.beneficial is not None for r in prior):
        return base
    # Learn availability feature space from prior verified typed feedback
    # only. Missing current keys carry no fictional factual value.
    known=tuple(r for r in prior if r.beneficial is not None)
    universe=tuple(sorted({k for r in known for k,_ in r.context}))
    if not 0<len(universe)<=6:
        return Decision("observe",0.,base.refs,"masked_context_unsupported_schema")
    try:
        episodes=tuple(Episode(r.ref,r.scope,_encode(r.context,universe),r.goal,r.beneficial) for r in known)
        encoded=Case(case.scope,_encode(ctx,universe),case.goal,case.evidence_refs)
        fitted=partition.train(episodes,case.scope)
        predicted=partition.predict(fitted,encoded)
    except ValueError:
        return Decision("observe",0.,base.refs,"masked_context_invalid_or_new_schema")
    refs=tuple(dict.fromkeys((*base.refs,*finding.refs,*predicted.refs)))
    if not set(refs)<=allowed:
        return Decision("observe",0.,base.refs,"masked_context_proof_withdrawn")
    strength=min(finding.score,predicted.score)
    if predicted.status=="obstacle" and strength>0:
        return Decision("ask_candidate",strength,refs,"validated_masked_benefit_transfer")
    if predicted.status=="clear" and strength>0:
        return Decision("wait",strength,refs,"validated_masked_nonbenefit_transfer")
    return Decision("observe",0.,refs,"masked_benefit_uncertain")
