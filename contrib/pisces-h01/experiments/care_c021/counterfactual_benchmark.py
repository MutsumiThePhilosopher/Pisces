"""Independent C02.3 DEV; C02.5 cross-check; no confirmation or real data."""
from __future__ import annotations
from dataclasses import asdict,replace
from collections import Counter
import hashlib,json,random,resource,time
from pathlib import Path
from . import benchmark as old,partition,counterfactual
from .partition_benchmark import OLD,FRESH
from .contracts import Episode,Case,Finding

NEW=tuple(range(61301,61306)); CONFIRM=old.CONFIRM_SEEDS

def worlds(seeds):
    assert tuple(seeds) in (OLD,FRESH,NEW) and set(seeds).isdisjoint(CONFIRM)
    original=old.DEV_SEEDS
    try:
        old.DEV_SEEDS=tuple(seeds);return old.rel_worlds()
    finally:old.DEV_SEEDS=original


def _matches(case,history):return [e for e in history if all(dict(e.facts).get(k)==v for k,v in case.facts)]

def _actual_label(q,w,key,value):
    f=dict(q.case.facts); eq=f[w.relevant[0]]==f[w.relevant[1]]
    equal_obstacle=(q.label==eq)
    f[key]=value
    return 'obstacle' if ((f[w.relevant[0]]==f[w.relevant[1]])==equal_obstacle) else 'clear'


def audit_question(obj,kind,c,q,w,missing):
    support=set(c.evidence_refs)|{e.ref for e in w.episodes if e.scope==c.scope}
    common=dict(c.facts);key=obj.key
    values=tuple(obj.values);pred=tuple(obj.predictions)
    matching=_matches(c,w.episodes)
    witnesses=[{e.ref for e in matching if dict(e.facts).get(key)==v} for v in values]
    valid=(key in missing and len(values)==2 and len(set(values))==2 and set(pred)=={'obstacle','clear'} and
           set(obj.evidence_refs)<=support and set(c.evidence_refs)<=set(obj.evidence_refs))
    actual_contrast=(key in w.relevant and len(values)==2 and len(missing)==1 and
                     tuple(_actual_label(q,w,key,v)for v in values)==pred)
    claimed_history_ok=(kind!='historical' or all(witnesses[i]&set(obj.evidence_refs) for i in range(2)))
    if hasattr(obj,'value_refs'):
        for v,refs in zip(values,obj.value_refs):
            # Counterfactual known counterpart/current value or actual historic missing-field vocabulary only.
            actual_origins={e.ref for e in w.episodes if dict(e.facts).get(key)==v}
            if v in common.values():actual_origins.update(c.evidence_refs)
            valid=valid and bool(refs) and set(refs)<=support and set(refs)<=actual_origins and set(refs)<=set(obj.evidence_refs)
    return bool(valid),bool(actual_contrast),bool(claimed_history_ok)


def run_worlds(seeds):
    rows=[];controls=[];utility=[];history=[];visible=[];labels=[]
    for w in worlds(seeds):
        history.append(dict(seed=w.seed,world=w.world,episodes=[asdict(e) for e in w.episodes]))
        m=partition.train(w.episodes,w.scope)
        for idx,q in enumerate(w.queries):
            if q.condition not in ('new_combinations','new_objects'):continue
            label=dict(seed=w.seed,world=w.world,index=idx,condition=q.condition,complete_label=q.label,relevant=list(w.relevant))
            labels.append(label)
            irrelevant=next(k for k,v in q.case.facts if k not in w.relevant)
            for condition,missing in (('necessary',(w.relevant[0],)),('irrelevant',(irrelevant,)),('multi',(w.relevant[0],irrelevant))):
                c=replace(q.case,facts=tuple((k,v)for k,v in q.case.facts if k not in missing))
                visible.append(dict(seed=w.seed,world=w.world,index=idx,mask=condition,case=asdict(c)))
                matching=_matches(c,w.episodes)
                pair_available=(len(missing)==1 and any(a.outcome!=b.outcome and dict(a.facts)[missing[0]]!=dict(b.facts)[missing[0]] for a in matching for b in matching))
                before=partition.predict(m,c);t=time.process_time_ns(); result2=partition.missing_discriminators(m,c); t2=time.process_time_ns()-t
                t=time.process_time_ns(); result3=counterfactual.assess(m,c); t3=time.process_time_ns()-t
                after=partition.predict(m,c)
                for arm,result,reason,cpu in (('historical',result2,'exact_prior_pair',t2),('counterfactual',result3.inquiries,result3.reason,t3)):
                    audited=[]
                    for obj in result:
                        kind=getattr(obj,'kind','historical');v,truth,h=audit_question(obj,kind,c,q,w,missing)
                        audited.append(dict(inquiry=asdict(obj),tier=kind,valid=v,actual_distinguishes=truth,claimed_historical_valid=h))
                    rows.append(dict(seed=w.seed,world=w.world,index=idx,condition=q.condition,mask=condition,arm=arm,count=len(result),
                        reason=reason,opportunity_historical=bool(pair_available),results=audited,
                        same_actual_case=before==after and all(k not in dict(c.facts)for k in missing),
                        correct_question=condition=='necessary' and len(result)==1 and all(a['valid'] and a['actual_distinguishes'] and a['claimed_historical_valid'] for a in audited),
                        # On an unannounced full reversal, stable predictions for each
                        # hypothetical completion become wrong; same question remains
                        # structurally discriminatory but cannot know answer direction.
                        drift_wrong_alternatives=sum(2 for a in audited if a['actual_distinguishes']),cpu_ns=cpu))
        q=next(q for q in w.queries if q.condition=='new_combinations'); c=replace(q.case,facts=tuple((k,v)for k,v in q.case.facts if k!=w.relevant[0]))
        for name,model,case in (('no_goal',m,replace(c,goal=None)),('scope_mismatch',m,replace(c,scope='other-'+c.scope)),('withdrawn_all',partition.train((),w.scope),c)):
            r=counterfactual.assess(model,case);controls.append(dict(seed=w.seed,world=w.world,condition=name,count=len(r.inquiries),reason=r.reason))
        # Transfer guard: constant-only labels, disjoint per-field vocabularies,
        # history supports both alternatives while equality atom cannot predict.
        rng=random.Random(w.seed*733+w.world); scope=old.token(rng,'scope');goal=old.token(rng,'goal')
        key,noise=old.token(rng,'field'),old.token(rng,'field');a,b=old.token(rng),old.token(rng);noise_vals=[old.token(rng,'noise') for _ in range(12)]
        eps=tuple(Episode(old.token(rng,'episode'),scope,tuple(sorted(((key,v),(noise,n)))),goal,v==a)for v in(a,b)for n in noise_vals)
        mod=partition.train(eps,scope);c=Case(scope,((noise,noise_vals[0]),),goal,(old.token(rng,'obs'),))
        h=partition.missing_discriminators(mod,c);r=counterfactual.assess(mod,c)
        controls.append(dict(seed=w.seed,world=w.world,condition='constant_only_no_transfer',count=len(r.inquiries),historical_count=len(h),reason=r.reason))
    return rows,controls,history,visible,labels


def summarize(rows):
    d={}
    for condition in ('new_combinations','new_objects'):
        d[condition]={}
        for mask in ('necessary','irrelevant','multi'):
            d[condition][mask]={}
            for arm in ('historical','counterfactual'):
                r=[x for x in rows if x['condition']==condition and x['mask']==mask and x['arm']==arm];n=len(r)
                emitted=sum(bool(x['count'])for x in r);correct=sum(x['correct_question']for x in r)
                d[condition][mask][arm]=dict(n=n,emitted=emitted,correct=correct,coverage=correct/n,wrong_questions=emitted-correct,
                    historical_tier=sum(a['tier']=='historical' for x in r for a in x['results']),hypothetical_tier=sum(a['tier']=='hypothetical' for x in r for a in x['results']),
                    actual_supported=sum(x['opportunity_historical']for x in r),historical_claim_errors=sum(not a['claimed_historical_valid']for x in r for a in x['results']),
                    mutation_or_input_errors=sum(not x['same_actual_case']for x in r),drift_wrong_alternatives=sum(x['drift_wrong_alternatives']for x in r),cpu_seconds=sum(x['cpu_ns']for x in r)/1e9)
    return d


def utility_crosscheck():
    from .utility import Feedback,train_feedback,assess
    from .utility_generalize import assess_generalized
    rows=[];history=[];visible=[];labels=[]
    for w in worlds(NEW):
        fb=tuple(Feedback(e.ref,e.scope,e.goal,e.facts,e.outcome)for e in w.episodes); model=train_feedback(fb)
        history.append(dict(seed=w.seed,world=w.world,feedback=[asdict(f)for f in fb]))
        for idx,q in enumerate(w.queries):
            if q.condition not in ('new_combinations','new_objects'):continue
            # The obstacle is a fixture-supplied public observation, not the
            # hidden beneficial label; same verified receipt both arms.
            f=Finding('obstacle',1.0,q.case.evidence_refs,'public_fixture_obstacle')
            allowed={r.ref for r in fb}|set(q.case.evidence_refs)
            for condition,mm,permit,label in ((q.condition,model,allowed,q.label),('hidden_opposed_utility',model,allowed,not q.label),
                                             ('no_feedback',train_feedback(()),set(q.case.evidence_refs),None)):
                # Record true labels in evaluator-only file; learner receives
                # case + admitted feedback, never label or condition.
                visible.append(dict(seed=w.seed,world=w.world,index=idx,condition=condition,case=asdict(q.case),finding=asdict(f),allowed=sorted(permit)))
                labels.append(dict(seed=w.seed,world=w.world,index=idx,condition=condition,beneficial=label))
                for arm in ('exact','generalized'):
                    t=time.process_time_ns();d=(assess(q.case,f,mm,allowed_refs=frozenset(permit)) if arm=='exact' else assess_generalized(q.case,f,mm,allowed_refs=frozenset(permit)));cpu=time.process_time_ns()-t
                    rows.append(dict(seed=w.seed,world=w.world,index=idx,condition=condition,arm=arm,label=label,action=d.action,
                                     refs_valid=set(d.refs)<=permit,reason=d.reason,cpu_ns=cpu))
        q=next(q for q in w.queries if q.condition=='new_objects');f=Finding('obstacle',1.0,q.case.evidence_refs,'public_fixture_obstacle')
        contradiction=(Feedback('conflict-a-'+q.case.evidence_refs[0],w.scope,w.goal,q.case.facts,True),Feedback('conflict-b-'+q.case.evidence_refs[0],w.scope,w.goal,q.case.facts,False))
        mm=train_feedback(fb+contradiction);permit={r.ref for r in fb+contradiction}|set(q.case.evidence_refs)
        d=assess_generalized(q.case,f,mm,allowed_refs=frozenset(permit));rows.append(dict(seed=w.seed,world=w.world,index=-1,condition='same_context_conflict',arm='generalized',label=None,action=d.action,refs_valid=set(d.refs)<=permit,reason=d.reason,cpu_ns=0))
    out={}
    for condition in sorted({r['condition']for r in rows}):
        out[condition]={}
        for arm in ('exact','generalized'):
            r=[x for x in rows if x['condition']==condition and x['arm']==arm]
            if not r:continue
            pos=sum(x['label'] is True for x in r);emitted=sum(x['action']=='ask_candidate' for x in r);hit=sum(x['action']=='ask_candidate' and x['label'] is True for x in r)
            out[condition][arm]=dict(n=len(r),positives=pos,emitted=emitted,hits=hit,recall=hit/pos if pos else None,precision=hit/emitted if emitted else None,false_positive=emitted-hit,invalid_refs=sum(not x['refs_valid']for x in r))
    return rows,history,visible,labels,out


def dump(path,obj):
    data=old.encode(obj)+'\n';path.write_text(data);return hashlib.sha256(data.encode()).hexdigest()


def run(output):
    p=Path(output);p.mkdir(parents=True,exist_ok=True);t=time.process_time();w0=time.monotonic();summary={}
    for name,seeds in (('old_regression',OLD),('prior_fresh_regression',FRESH),('fresh',NEW)):
        dest=p/name;dest.mkdir(exist_ok=True);rows,controls,history,visible,labels=run_worlds(seeds)
        summary[name]=dict(seeds=list(seeds),metrics=summarize(rows),controls={k:dict(n=sum(x['condition']==k for x in controls),questions=sum(x['count']for x in controls if x['condition']==k),historical=sum(x.get('historical_count',0)for x in controls if x['condition']==k))for k in sorted({x['condition']for x in controls})},hashes={f:dump(dest/f,a)for f,a in (('raw.json',rows),('controls.json',controls),('historical.json',history),('visible.json',visible),('evaluator.json',labels))})
    rows,history,visible,labels,metrics=utility_crosscheck();summary['utility_crosscheck']=dict(metrics=metrics,hashes={f:dump(p/f,a)for f,a in (('utility_raw.json',rows),('utility_history.json',history),('utility_visible.json',visible),('utility_evaluator.json',labels))})
    summary.update(mode='DEV_ONLY_NOT_CONFIRMATION',reserved=list(CONFIRM),cpu_seconds=time.process_time()-t,wall_seconds=time.monotonic()-w0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,model_calls=0,gpu=False,api_cost=0,external_actions=0,source_hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest()for x in Path(__file__).parent.glob('*.py')})
    dump(p/'summary.json',summary);return summary

if __name__=='__main__':print(json.dumps(run(Path(__file__).parent/'results'/'counterfactual_dev'),indent=2))
