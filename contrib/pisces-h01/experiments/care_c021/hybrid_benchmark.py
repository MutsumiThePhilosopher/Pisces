"""C02.3b fresh and regression evaluation; no changes to frozen earlier results."""
from dataclasses import asdict,replace
import hashlib,random,resource,time
from pathlib import Path
from . import benchmark as old,partition,counterfactual,counterfactual_hybrid
from .counterfactual_benchmark import OLD,FRESH,NEW,audit_question,dump
from .contracts import Episode,Case

FRESH_HYBRID=tuple(range(71401,71406));CONFIRM=old.CONFIRM_SEEDS
ARMS=(('original',counterfactual.assess),('hybrid',counterfactual_hybrid.assess))

def worlds(seeds):
    assert tuple(seeds) in (OLD,FRESH,NEW,FRESH_HYBRID) and set(seeds).isdisjoint(CONFIRM)
    current=old.DEV_SEEDS
    try:old.DEV_SEEDS=tuple(seeds);return old.rel_worlds()
    finally:old.DEV_SEEDS=current

def run_split(seeds):
    rows=[];source=[];visible=[];evaluator=[]
    for w in worlds(seeds):
        m=partition.train(w.episodes,w.scope);source.append(dict(seed=w.seed,world=w.world,kind='equality',episodes=[asdict(e)for e in w.episodes]))
        for idx,q in enumerate(w.queries):
            if q.condition not in ('new_combinations','new_objects'):continue
            irrelevant=next(k for k,v in q.case.facts if k not in w.relevant)
            for condition,missing in (('necessary',(w.relevant[0],)),('irrelevant',(irrelevant,)),('multi',(w.relevant[0],irrelevant))):
                c=replace(q.case,facts=tuple((k,v)for k,v in q.case.facts if k not in missing))
                visible.append(dict(seed=w.seed,world=w.world,index=idx,mask=condition,case=asdict(c)))
                evaluator.append(dict(seed=w.seed,world=w.world,index=idx,mask=condition,relevant=list(w.relevant),complete_lab=q.label,rule_class=q.condition))
                before=partition.predict(m,c)
                for name,fn in ARMS:
                    t=time.process_time_ns();r=fn(m,c);cpu=time.process_time_ns()-t
                    audits=[]
                    for o in r.inquiries:
                        valid,truth,hist=audit_question(o,o.kind,c,q,w,missing)
                        audits.append(dict(inquiry=asdict(o),valid=valid,correct_contrast=truth,history_claim_valid=hist))
                    rows.append(dict(seed=w.seed,world=w.world,index=idx,condition=q.condition,mask=condition,arm=name,count=len(audits),
                        reason=r.reason,results=audits,correct=(condition=='necessary' and len(audits)==1 and all(x['valid'] and x['correct_contrast'] and x['history_claim_valid'] for x in audits)),
                        unchanged=(before==partition.predict(m,c)),cpu_ns=cpu))
        # Independent constant-only relation from another RNG; keys have disjoint
        # vocabularies so no transferable equality atom is an alternative.
        rng=random.Random(w.seed*907+w.world*103);scope=old.token(rng,'scope');goal=old.token(rng,'goal');key=old.token(rng,'field');noise=old.token(rng,'field');a=old.token(rng,'constant');b=old.token(rng,'other');noise_vals=tuple(old.token(rng,'context')for _ in range(12)); fresh_noise=old.token(rng,'fresh')
        polarity=bool(rng.randrange(2));truth=lambda v:(v==a)==polarity
        eps=tuple(Episode(old.token(rng,'receipt'),scope,tuple(sorted(((key,v),(noise,n)))),goal,truth(v))for v in(a,b)for n in noise_vals)
        mod=partition.train(eps,scope);source.append(dict(seed=w.seed,world=w.world,kind='constant',episodes=[asdict(e)for e in eps]))
        # At least 3 distinct known contextual pairs per constant goal, plus
        # unsupported and irrelevant/multi masks.
        for j,n in enumerate((*noise_vals[:3],fresh_noise)):
            case=Case(scope,((noise,n),),goal,(old.token(rng,'obs'),));conditions=[('constant_supported' if j<3 else 'constant_unsupported',case,key)]
            if j==0:
                conditions.extend((('constant_irrelevant',replace(case,facts=((key,a),)),noise),('constant_multi',replace(case,facts=()),None)))
            for cond,c,k in conditions:
                visible.append(dict(seed=w.seed,world=w.world,index=j,mask=cond,case=asdict(c)))
                evaluator.append(dict(seed=w.seed,world=w.world,index=j,mask=cond,constant_key=key,constant_value=a,polarity=polarity))
                before=partition.predict(mod,c);cited={e.ref for e in eps}|set(c.evidence_refs)
                previous=[e for e in eps if all(dict(e.facts).get(k0)==v0 for k0,v0 in c.facts)]
                for name,fn in ARMS:
                    t=time.process_time_ns();r=fn(mod,c);cpu=time.process_time_ns()-t
                    outcomes=[]
                    for x in r.inquiries:
                        valid=(x.key==k and x.kind=='historical' and len(x.values)==2 and len(set(x.values))==2 and set(x.evidence_refs)<=cited and set(c.evidence_refs)<=set(x.evidence_refs))
                        hist=bool(valid and all(set(refs)&{e.ref for e in previous if dict(e.facts).get(k)==v} for v,refs in zip(x.values,x.value_refs)))
                        correct=bool(k==key and tuple('obstacle' if truth(v) else 'clear' for v in x.values)==x.predictions)
                        outcomes.append(dict(inquiry=asdict(x),valid=bool(valid),correct_contrast=correct,history_claim_valid=hist))
                    rows.append(dict(seed=w.seed,world=w.world,index=j,condition=cond,mask=cond,arm=name,count=len(outcomes),reason=r.reason,results=outcomes,
                                     correct=cond=='constant_supported' and len(outcomes)==1 and all(x['valid'] and x['correct_contrast'] and x['history_claim_valid'] for x in outcomes),unchanged=(before==partition.predict(mod,c)),cpu_ns=cpu))
    return rows,source,visible,evaluator

def summary(rows):
    d={}
    for condition,mask in sorted({(x['condition'],x['mask'])for x in rows}):
        d[condition+':'+mask]={}
        for arm,_ in ARMS:
            r=[x for x in rows if x['condition']==condition and x['mask']==mask and x['arm']==arm];emitted=sum(bool(x['count'])for x in r);correct=sum(x['correct']for x in r)
            d[condition+':'+mask][arm]=dict(n=len(r),emitted=emitted,correct=correct,wrong=emitted-correct,
                historical=sum(x['inquiry']['kind']=='historical'for a in r for x in a['results']),hypothetical=sum(x['inquiry']['kind']=='hypothetical'for a in r for x in a['results']),
                ref_errors=sum(not x['valid']or not x['history_claim_valid']for a in r for x in a['results']),mutations=sum(not x['unchanged']for x in r),cpu_seconds=sum(x['cpu_ns']for x in r)/1e9)
    return d

def run(output):
    p=Path(output);p.mkdir(parents=True,exist_ok=True);t=time.process_time();w0=time.monotonic();d={}
    for split,seeds in (('old_regression',OLD),('old_fresh_regression',FRESH),('previous_c023_regression',NEW),('fresh',FRESH_HYBRID)):
        q=p/split;q.mkdir(exist_ok=True);r,h,v,e=run_split(seeds);d[split]=dict(seeds=list(seeds),metrics=summary(r),hashes={n:dump(q/n,a)for n,a in (('raw.json',r),('historical.json',h),('visible.json',v),('evaluator.json',e))})
    d.update(mode='DEV_NOT_CONFIRMATION',reserved=list(CONFIRM),cpu_seconds=time.process_time()-t,wall_seconds=time.monotonic()-w0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,api_cost=0,gpu=False,model_calls=0,source_hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest()for x in Path(__file__).parent.glob('*.py')})
    dump(p/'summary.json',d);return d

if __name__=='__main__':print(run(Path(__file__).parent/'results'/'hybrid_dev'))
