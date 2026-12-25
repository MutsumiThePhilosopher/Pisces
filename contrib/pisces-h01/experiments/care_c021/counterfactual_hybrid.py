"""C02.3b: preserve verified historical distinction before extrapolation.

The counterfactual extrapolator requires a transferable pair comparison;
that requirement should not discard a genuinely observed compatible pair
under a constant rule. Exactly one missing field remains mandatory.
"""
from .counterfactual import Inquiry, InquiryResult, assess as extrapolate
from .partition import missing_discriminators,predict
from .relational import MAX_REFS

def assess(model,case):
    start=predict(model,case)
    if start.reason!="missing_required_input":
        return InquiryResult((),"not_a_supported_missing_input_case")
    goal=next(g for g in model.goals if g.goal==case.goal)
    facts=dict(case.facts)
    missing=tuple(k for k in goal.required_fields if k not in facts)
    if len(missing)!=1:
        return InquiryResult((),"not_exactly_one_missing_field")
    key=missing[0]
    for d in missing_discriminators(model,case):
        if d.key!=key or set(d.predictions)!={"clear","obstacle"}:
            continue
        samples={}
        for signature,ref in goal.historical_examples:
            old=dict(signature)
            if all(old.get(k)==v for k,v in facts.items()) and old[key] in d.values:
                samples.setdefault(old[key],ref)
        if not all(v in samples for v in d.values):
            continue
        refs=tuple(dict.fromkeys((*d.evidence_refs,*(samples[v] for v in d.values))))
        if len(refs)>MAX_REFS:
            continue
        return InquiryResult((Inquiry(key,d.values,d.predictions,"historical",refs,
                                      tuple((samples[v],) for v in d.values)),),
                             "preserved_historical_completion_pair")
    return extrapolate(model,case)

def propose(model,case):
    return assess(model,case).inquiries
