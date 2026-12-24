"""Separate C02.2 independent DEV and exact C02.1 regression. No confirmation."""
from __future__ import annotations
from dataclasses import asdict,replace
from collections import Counter,defaultdict
import hashlib,json
from pathlib import Path
import random,resource,time
from . import benchmark as old
from . import relational,partition
from .contracts import Finding

FRESH=tuple(range(51201,51206)); OLD=old.DEV_SEEDS; CONFIRM=old.CONFIRM_SEEDS
ARMS=(*old.REL_ARMS,'forced_obstacle','partition')


def worlds(seeds):
    assert set(seeds).isdisjoint(CONFIRM) and tuple(seeds) in (OLD,FRESH)
    original=old.DEV_SEEDS
    try:
        old.DEV_SEEDS=tuple(seeds)
        return old.rel_worlds()
    finally:
        old.DEV_SEEDS=original


def sha(content):return hashlib.sha256(content.encode()).hexdigest()


def _status(label):return old._status(label)


def run_split(seeds):
    raw=[]; visible=[]; histories={}; labels=[]; fits=[]; questions=[]
    for w in worlds(seeds):
        cache={}
        for idx,(condition,case,label,expect,eps) in enumerate(old.rel_queries(w)):
            uid=f'{w.seed}:{w.world}:{idx}'
            h=sha(old.encode([asdict(e) for e in eps]))
            histories[h]=[asdict(e) for e in eps]
            visible.append({'id':uid,'history_id':h,'case':asdict(case)})
            labels.append({'id':uid,'condition':condition,'label':label,'expected_abstain':expect})
            if h not in cache:
                t=time.process_time_ns();m1=relational.train(eps,w.scope);t1=time.process_time_ns()-t
                t=time.process_time_ns();m2=partition.train(eps,w.scope);t2=time.process_time_ns()-t
                cache[h]=(m1,m2)
                fits.append(dict(history_id=h,scope=w.scope,seed=w.seed,world=w.world,sparse_cpu_ns=t1,partition_cpu_ns=t2,
                                 goals=[dict(goal=g.goal,status=g.status,width=g.width,partitions=len(g.partitions),fit_count=g.fit_count,validation_count=g.validation_count,atoms=g.atoms,required_fields=list(g.required_fields),signatures=g.signatures) for g in m2.goals]))
            m1,m2=cache[h]
            for arm in ARMS:
                t=time.process_time_ns()
                if arm=='learned':result=relational.predict(m1,case)
                elif arm=='partition':result=partition.predict(m2,case)
                elif arm=='forced_obstacle':result=Finding('obstacle',0.5,(),'forced_fixed_binary_no_knowledge')
                else:result=old.baseline_predict(arm,eps,case)
                cpu=time.process_time_ns()-t
                raw.append(dict(id=uid,seed=w.seed,world=w.world,condition=condition,arm=arm,label=label,expected_abstain=expect,
                                status=result.status,score=result.score,reason=result.reason,source_refs=list(result.refs),
                                evidence_valid=all(r in {e.ref for e in eps if e.scope==case.scope}|set(case.evidence_refs) for r in result.refs),
                                correct=(result.status=='unknown' if expect else result.status==_status(label)),
                                committed=result.status!='unknown',cpu_ns=cpu))
        m=partition.train(w.episodes,w.scope)
        # Query-opportunity stress on both heldout new pairs and never-seen values.
        for idx,q in enumerate(w.queries):
            if q.condition not in ('new_combinations','new_objects'):continue
            irrelevant=next(k for k,v in q.case.facts if k not in w.relevant)
            for kind,key in (('necessary',w.relevant[0]),('irrelevant',irrelevant)):
                c=replace(q.case,facts=tuple((k,v) for k,v in q.case.facts if k!=key))
                t=time.process_time_ns(); d=partition.missing_discriminators(m,c); result=partition.predict(m,c);cpu=time.process_time_ns()-t
                # Determine whether an exact observed discriminatory pair exists,
                # independent of algorithm output. This is evaluator-only.
                matching=[e for e in w.episodes if all(dict(e.facts).get(k)==v for k,v in c.facts)]
                available=any(a.outcome!=b.outcome and dict(a.facts)[key]!=dict(b.facts)[key] for a in matching for b in matching)
                valid=[]
                for x in d:
                    cited=set(x.evidence_refs); valid.append(bool(set(x.predictions)=={'clear','obstacle'} and x.key==key and
                        all(r in {e.ref for e in w.episodes}|set(c.evidence_refs)for r in cited) and all(any(dict(e.facts)[x.key]==v and e.ref in cited for e in matching)for v in x.values)))
                questions.append(dict(seed=w.seed,world=w.world,query=idx,condition=q.condition,mask=kind,missing_key=key,
                    current=asdict(c),predict_status=result.status,predict_reason=result.reason,opportunity_pair=available,
                    candidates=[asdict(x) for x in d],valid=all(valid),candidate_count=len(d),cpu_ns=cpu))
    return raw,visible,histories,labels,fits,questions


def summarize(raw):
    summary={}
    for cond in sorted({r['condition'] for r in raw}):
        summary[cond]={}
        for arm in ARMS:
            rs=[r for r in raw if r['condition']==cond and r['arm']==arm]; committed=[r for r in rs if r['committed']]
            n=len(rs);correct=sum(r['correct'] for r in rs)
            summary[cond][arm]=dict(n=n,correct=correct,accuracy=correct/n,committed=len(committed),
                wrong_committed=sum(not r['correct'] for r in committed),conditional_accuracy=sum(r['correct'] for r in committed)/len(committed) if committed else None,
                invalid_refs=sum(not r['evidence_valid'] for r in rs),cpu_seconds=sum(r['cpu_ns'] for r in rs)/1e9)
    return summary


def summarize_questions(rows):
    out={}
    for cond in sorted({r['condition'] for r in rows}):
        out[cond]={}
        for mask in ('necessary','irrelevant'):
            a=[r for r in rows if r['mask']==mask and r['condition']==cond]
            out[cond][mask]=dict(n=len(a),unknown=sum(r['predict_status']=='unknown' for r in a),
                opportunity_pairs=sum(r['opportunity_pair'] for r in a),with_candidate=sum(bool(r['candidate_count']) for r in a),
                supported_candidates=sum(r['opportunity_pair'] and bool(r['candidate_count']) and r['valid'] for r in a),
                invalid_candidates=sum(bool(r['candidate_count']) and (not r['valid'] or not r['opportunity_pair']) for r in a),
                cpu_seconds=sum(r['cpu_ns'] for r in a)/1e9)
    return out


def utility_ref_integration():
    from .utility import Feedback,train_feedback,assess
    results=[]
    for w in worlds(FRESH):
        m=partition.train(w.episodes,w.scope)
        # Pick an obstacle prediction by model output, not evaluator label.
        for q in w.queries:
            if q.condition!='new_objects':continue
            c=q.case;finding=partition.predict(m,c)
            if finding.status=='obstacle':break
        else:continue
        fb=tuple(Feedback(f'utility-fb-{w.seed}-{w.world}-{i}',c.scope,c.goal,c.facts,True) for i in range(2));
        u=train_feedback(fb);allowed={e.ref for e in w.episodes}|set(c.evidence_refs)|{f.ref for f in fb}
        historical=next(r for r in finding.refs if r not in c.evidence_refs)
        for condition,permit in (('all_admitted',allowed),('withdraw_finding_history',allowed-{historical}),('withdraw_feedback',allowed-{fb[0].ref})):
            decision=assess(c,finding,u,allowed_refs=frozenset(permit));results.append(dict(seed=w.seed,world=w.world,condition=condition,case=asdict(c),finding=asdict(finding),decision=asdict(decision),valid_refs=set(decision.refs)<=permit))
    return results


def run(output):
    p=Path(output);p.mkdir(parents=True,exist_ok=True);t0=time.process_time();w0=time.monotonic();out={}
    for name,seeds in (('regression',OLD),('fresh',FRESH)):
        target=p/name;target.mkdir(exist_ok=True)
        raw,visible,histories,labels,fits,questions=run_split(seeds)
        hashes={}
        for fname,data in (('visible.json',visible),('training.json',histories),('evaluator.json',labels),('fit.json',fits),('question_rows.json',questions)):
            content=old.encode(data)+'\n';(target/fname).write_text(content);hashes[fname]=sha(content)
        content=''.join(old.encode(r)+'\n' for r in raw);(target/'raw.jsonl').write_text(content);hashes['raw.jsonl']=sha(content)
        out[name]=dict(seeds=list(seeds),data_hashes=hashes,metrics=summarize(raw),questions=summarize_questions(questions),
                       train_cpu_seconds=sum(x['partition_cpu_ns']+x['sparse_cpu_ns'] for x in fits)/1e9,
                       fit_states=dict(Counter(g['status'] for x in fits for g in x['goals'])))
        # Exact original rows regression on deterministic fields (new arms ignored).
        if name=='regression':
            earlier=[json.loads(s) for s in (Path(__file__).parent/'results/rel_raw.jsonl').read_text().splitlines()]
            keys=('id','condition','arm','label','expected_abstain','status','score','reason','source_refs','correct','committed','evidence_valid')
            out[name]['c021_legacy_deterministic_equal']=([tuple(r[k] for k in keys) for r in earlier]==[tuple(r[k] for k in keys) for r in raw if r['arm'] in old.REL_ARMS])
    legacy,_,_=old.run_utility(); prior=[json.loads(s) for s in (Path(__file__).parent/'results/utility_raw.jsonl').read_text().splitlines()]
    for r in legacy+prior:
        r.pop('cpu_ns',None);r.pop('train_cpu_ns',None)
    out['utility_legacy_equal']=legacy==prior
    integration=utility_ref_integration();(p/'utility_ref_integration.json').write_text(old.encode(integration)+'\n')
    out['utility_integration']={c:dict(n=sum(x['condition']==c for x in integration),asks=sum(x['condition']==c and x['decision']['action']=='ask_candidate' for x in integration),invalid_refs=sum(x['condition']==c and not x['valid_refs'] for x in integration)) for c in sorted({x['condition']for x in integration})}
    out.update(mode='DEV_NOT_CONFIRMATION',reserved=list(CONFIRM),gpu=False,model_calls=0,api_cost=0,external_actions=0,cpu_seconds=time.process_time()-t0,wall_seconds=time.monotonic()-w0,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      source_hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in Path(__file__).parent.glob('*.py')})
    (p/'summary.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');return out

if __name__=='__main__':print(json.dumps(run(Path(__file__).parent/'results'/'partition_dev'),indent=2))
