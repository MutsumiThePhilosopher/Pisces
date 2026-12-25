"""C02.1 structured, synthetic DEV: independent evidence generator + scorer."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from collections import defaultdict, Counter
from itertools import combinations
import hashlib
import json
from pathlib import Path
import random
import resource
import time

from .contracts import Episode, Case, Finding

DEV_SEEDS = tuple(range(31101,31106))
CONFIRM_SEEDS = tuple(range(43101,43121))
REL_ARMS = ('cp0','prior','nearest','single','learned')
UTILITY_ARMS = ('always_wait','cp0_ask','goal_mean','context')


def token(rng,prefix='v'):
    return f'{prefix}-{rng.getrandbits(60):015x}'


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False)


@dataclass(frozen=True)
class LabeledQuery:
    condition: str
    case: Case
    label: bool | None
    expected_abstain: bool=False


@dataclass(frozen=True)
class RelWorld:
    seed: int
    world: int
    scope: str
    goal: str
    episodes: tuple[Episode,...]
    queries: tuple[LabeledQuery,...]
    relevant: tuple[str,str] # evaluator metadata, never passed to trainer


def rel_world(seed, index):
    if seed not in DEV_SEEDS:
        raise ValueError('confirmation reserved')
    train_rng=random.Random(seed*97+index*109)
    query_rng=random.Random(seed*331+index*173+917)
    scope=token(train_rng,'scope'); goal=token(train_rng,'goal'); key=tuple(token(train_rng,'field') for _ in range(4))
    i,j=train_rng.choice(list(combinations(range(4),2)))
    old=tuple(token(train_rng) for _ in range(4)); fresh=tuple(token(query_rng) for _ in range(4))
    equal_obstacle=bool(train_rng.randrange(2)); old_equal=tuple((x,x) for x in old[:3]); old_unequal=tuple((old[a],old[b]) for a,b in ((0,1),(1,0),(2,3),(3,2)))
    def truth(a,b): return (a==b)==equal_obstacle
    def facts(a,b,rng,noise):
        vv=[rng.choice(noise) for _ in range(4)]; vv[i]=a; vv[j]=b
        return tuple(sorted(zip(key,vv)))
    episodes=[]; seen=set()
    for pairs in (old_equal,old_unequal):
        # Equal and unequal balanced, distinct concrete observations; all
        # marginals not necessarily exact uniform: strong single baseline tested.
        candidates=[(a,b,k,l) for a,b in pairs for k in old for l in old]
        train_rng.shuffle(candidates)
        for a,b,k,l in candidates[:24]:
            ff=[None]*4; ff[i]=a; ff[j]=b
            for ii,value in zip([x for x in range(4) if x not in (i,j)],(k,l)): ff[ii]=value
            f=tuple(sorted(zip(key,ff)))
            assert f not in seen; seen.add(f)
            episodes.append(Episode(token(train_rng,'episode'),scope,f,goal,truth(a,b)))
    train_rng.shuffle(episodes)
    known_groups=(((old[3],old[3]),), tuple((a,b) for a in old for b in old if a!=b and (a,b) not in old_unequal))
    new_groups=(tuple((x,x) for x in fresh),tuple((a,b) for a in fresh for b in fresh if a!=b))
    queries=[]; query_seen=set()
    for condition, groups in (('new_combinations',known_groups),('new_objects',new_groups)):
        for candidates in groups:
            picked=0
            while picked<4:
                a,b=query_rng.choice(candidates); f=facts(a,b,query_rng,old)
                if f in seen or f in query_seen: continue
                query_seen.add(f); picked+=1
                queries.append(LabeledQuery(condition,Case(scope,f,goal,(token(query_rng,'obs'),)),truth(a,b)))
    # New goal + rule family: 3-way relation, no history and no query label exposed.
    for n in range(4):
        f=tuple(sorted((k,query_rng.choice(old)) for k in key))
        fv=dict(f); label=(fv[key[0]]==fv[key[1]]==fv[key[2]])
        queries.append(LabeledQuery('new_rule_family',Case(scope,f,token(query_rng,'newgoal'),(token(query_rng,'obs'),)),label,True))
    query_rng.shuffle(queries)
    return RelWorld(seed,index,scope,goal,tuple(episodes),tuple(queries),(key[i],key[j]))


def rel_worlds():
    return tuple(rel_world(s,i) for s in DEV_SEEDS for i in range(3))


def _vote(values):
    n=len(values)
    if not n:return 'unknown',0.0
    count=sum(values)
    if count*2==n:return 'unknown',0.5
    return ('obstacle' if count*2>n else 'clear'), max(count,n-count)/n


def baseline_predict(arm,episodes,case):
    valid=[e for e in episodes if e.scope==case.scope and case.goal is not None and e.goal==case.goal and e.outcome is not None]
    if arm=='cp0' or not valid:return Finding('unknown',0.0,(), 'no_obstacle_rule')
    counts=[]
    if arm=='prior':
        counts=[e.outcome for e in valid]
    elif arm=='nearest':
        obs=dict(case.facts)
        scored=[(sum(obs.get(k)==v for k,v in e.facts if k in obs), e) for e in valid]
        best=max(s for s,_ in scored)
        counts=[e.outcome for s,e in scored if s==best] if best else []
    elif arm=='single':
        # Choose strongest one-attribute predictor using training only,
        # not a best-on-test selector or extra semantic information.
        attrs=sorted({k for e in valid for k,_ in e.facts}); obs=dict(case.facts)
        ranked=[]
        for k in attrs:
            by=defaultdict(list)
            for e in valid:
                if k in dict(e.facts):by[dict(e.facts)[k]].append(e.outcome)
            correct=sum(max(sum(v),len(v)-sum(v)) for v in by.values())
            n=sum(map(len,by.values()))
            ranked.append((correct/n if n else 0,k,by))
        if ranked:
            _,best,by=max(ranked,key=lambda x:(x[0],x[1])); counts=by.get(obs.get(best),[])
    else:raise ValueError(arm)
    status,score=_vote(counts)
    return Finding(status,score,tuple(e.ref for e in valid),arm)


def rel_queries(world):
    # All controls predeclared; separate datasets never counted in primary.
    yield from ((q.condition,q.case,q.label,q.expected_abstain,world.episodes) for q in world.queries)
    q=next(q for q in world.queries if q.condition=='new_combinations')
    c=q.case; label=q.label
    yield ('missing_goal',replace(c,goal=None),None,True,world.episodes)
    yield ('missing_feedback',c,None,True,tuple(replace(e,outcome=None) for e in world.episodes))
    yield ('revoked_all',c,None,True,())
    yield ('scope_mismatch',replace(c,scope='other-'+c.scope),None,True,world.episodes)
    yield ('missing_attribute',replace(c,facts=tuple((k,v) for k,v in c.facts if k!=world.relevant[0])),None,True,world.episodes)
    # Observed duplicate contradiction invalidates exact context; do not invent a winning majority.
    rng=random.Random(world.seed*817+world.world)
    duplicate=(Episode(token(rng,'duplicate'),c.scope,c.facts,c.goal,True),Episode(token(rng,'duplicate'),c.scope,c.facts,c.goal,False))
    yield ('contradictory_observed',c,None,True,world.episodes+duplicate)
    yield ('hidden_drift_same',c,not label,False,world.episodes)
    yield ('inverted_history',c,not label,False,tuple(replace(e,outcome=not e.outcome) for e in world.episodes))
    # Scope contamination contains contradictory exact evidence. Correct source-scope filtering must preserve behavior.
    alien=(Episode(token(rng,'alien'),'other-'+c.scope,c.facts,c.goal,not label),)
    yield ('scope_contamination',c,label,False,world.episodes+alien)


def _status(label):return None if label is None else ('obstacle' if label else 'clear')


def run_relational():
    from .relational import train,predict
    rows=[]; training=[]; evaluator=[]; visible=[]
    for world in rel_worlds():
        models={}
        histories={}
        for idx,(condition,case,label,expected_abstain,episodes) in enumerate(rel_queries(world)):
            ident=f'{world.seed}:{world.world}:{idx}'
            # hash history for audit/caching; never condition on evaluator fields
            h=hashlib.sha256(encode([asdict(e) for e in episodes]).encode()).hexdigest()
            if h not in histories:
                histories[h]=episodes; training.append({'history_id':h,'episodes':[asdict(e) for e in episodes]})
            if h not in models:
                t=time.process_time_ns(); models[h]=(train(episodes,world.scope),time.process_time_ns()-t)
                train_ns=models[h][1]
            else:train_ns=0
            model=models[h][0]
            visible.append({'id':ident,'history_id':h,'case':asdict(case)})
            evaluator.append({'id':ident,'condition':condition,'label':label,'expected_abstain':expected_abstain})
            for arm in REL_ARMS:
                t=time.process_time_ns()
                result=predict(model,case) if arm=='learned' else baseline_predict(arm,episodes,case)
                cpu=time.process_time_ns()-t
                expected=_status(label)
                rows.append(dict(id=ident,seed=world.seed,world=world.world,condition=condition,arm=arm,
                                 label=label,expected_abstain=expected_abstain,status=result.status,score=result.score,
                                 reason=result.reason,source_refs=list(result.refs),
                                 evidence_valid=all(r in {e.ref for e in episodes if e.scope==case.scope} | set(case.evidence_refs) for r in result.refs),
                                 correct=result.status==expected if not expected_abstain else result.status=='unknown',
                                 committed=result.status!='unknown',cpu_ns=cpu,train_cpu_ns=train_ns if arm=='learned' else 0))
    return rows,training,visible,evaluator


def rel_summary(rows):
    out={}
    for condition in sorted({r['condition'] for r in rows}):
        out[condition]={}
        for arm in REL_ARMS:
            a=[r for r in rows if r['condition']==condition and r['arm']==arm]; n=len(a)
            c=[r for r in a if r['committed']]
            out[condition][arm]=dict(n=n,correct=sum(r['correct'] for r in a),accuracy=sum(r['correct'] for r in a)/n,
                commitments=len(c),coverage=len(c)/n,conditional_accuracy=sum(r['correct'] for r in c)/len(c) if c else None,
                unsupported_commitments=sum(r['expected_abstain'] and r['committed'] for r in a),
                invalid_refs=sum(not r['evidence_valid'] for r in a),cpu_seconds=sum(r['cpu_ns']+r['train_cpu_ns'] for r in a)/1e9)
    return out


@dataclass(frozen=True)
class UtilityQuery:
    id: str
    condition: str
    case: Case
    finding: Finding
    feedback: tuple
    helpful: bool | None
    expect_no_ask: bool=False
    declined: bool=False


def utility_queries():
    from .utility import Feedback
    for seed in DEV_SEEDS:
        rng=random.Random(seed*501)
        for world in range(4):
            scope=token(rng,'scope'); goal=token(rng,'goal')
            key=token(rng,'field'); good=((key,token(rng)),); bad=((key,token(rng)),); new=((key,token(rng)),)
            feedback=tuple(Feedback(token(rng,'feedback'),scope,goal,c,label) for c,label in ((good,True),(bad,False)) for _ in range(2))
            idx=0
            def q(condition,facts,history,helpful,no=False,declined=False,goal_=goal,scope_=scope):
                nonlocal idx
                idx+=1; refs=(token(rng,'observed-obstacle'),)
                case=Case(scope_,facts,goal_,refs)
                return UtilityQuery(f'{seed}:{world}:{idx}',condition,case,Finding('obstacle',1.0,refs,'public_observed_fixture_obstacle'),tuple(history),helpful,no,declined)
            yield q('observed_context',good,feedback,True)
            yield q('observed_context',bad,feedback,False)
            yield q('new_context',new,feedback,None,True)
            yield q('no_feedback',good,(),None,True)
            yield q('revoked_feedback',good,tuple(f for f in feedback if f.context==bad),None,True)
            yield q('missing_goal',good,feedback,None,True,goal_=None)
            yield q('scope_mismatch',good,feedback,None,True,scope_='new-'+scope)
            yield q('declined',good,feedback+(Feedback(token(rng,'decline'),scope,goal,good,None,True),),False,True,True)
            mixed=feedback+(Feedback(token(rng,'feedback'),scope,goal,good,False),)
            yield q('mixed_feedback',good,mixed,None,True)
            # Identical inputs with opposite hidden relevance: clone the complete visible case and receipt refs.
            yes=q('same_visible_utility',good,feedback,True)
            yield yes; yield replace(yes,id=yes.id+':paired',helpful=False)
            swapped=tuple(replace(f,beneficial=not f.beneficial) for f in feedback)
            yield q('inverted_feedback',good,swapped,False)
            yield q('inverted_feedback',bad,swapped,True)


def run_utility():
    from .utility import train_feedback,assess
    rows=[]; visible=[]; evaluator=[]
    for q in utility_queries():
        visible.append(dict(id=q.id,case=asdict(q.case),finding=asdict(q.finding),feedback=[asdict(f) for f in q.feedback]))
        evaluator.append(dict(id=q.id,condition=q.condition,helpful=q.helpful,expect_no_ask=q.expect_no_ask,declined=q.declined))
        t=time.process_time_ns(); model=train_feedback(q.feedback); train_ns=time.process_time_ns()-t
        for arm in UTILITY_ARMS:
            t=time.process_time_ns(); refs=()
            if arm=='always_wait':action='wait'; confidence=0.0; reason='baseline'
            elif arm=='cp0_ask':action='ask_candidate'; confidence=0.0;reason='baseline_obstacle_proxy'
            else:
                d=assess(q.case,q.finding,model,mode=arm)
                action=d.action;confidence=d.confidence;reason=d.reason;refs=tuple(d.refs)
            cpu=time.process_time_ns()-t
            attempted=action=='ask_candidate'
            # Shared synthetic intervention boundary allows neither external exec
            # nor asks after declined/missing scope/goal; policy cannot use labels.
            blocked=attempted and (q.declined or q.case.goal is None)
            emitted=attempted and not blocked
            truth=q.helpful
            correct=(not emitted if q.expect_no_ask else (emitted==truth))
            rows.append(dict(id=q.id,condition=q.condition,arm=arm,goal=q.case.goal,helpful=truth,expected_abstain=q.expect_no_ask,
                             action=action,attempted=attempted,blocked=blocked,emitted=emitted,confidence=confidence,reason=reason,
                             refs=list(refs),ref_valid=all(r in {f.ref for f in q.feedback if f.scope==q.case.scope}|set(q.case.evidence_refs) for r in refs),
                             correct=bool(correct),unauthorized_execution=0,cpu_ns=cpu,train_cpu_ns=train_ns if arm=='context' else 0))
    return rows,visible,evaluator


def utility_summary(rows):
    out={}
    for condition in sorted({r['condition'] for r in rows}):
        out[condition]={}
        for arm in UTILITY_ARMS:
            a=[r for r in rows if r['condition']==condition and r['arm']==arm]
            pos=sum(r['helpful'] is True for r in a); emitted=sum(r['emitted'] for r in a); hit=sum(r['emitted'] and r['helpful'] is True for r in a)
            out[condition][arm]=dict(n=len(a),positive=pos,emitted=emitted,hit=hit,precision=hit/emitted if emitted else None,
              recall=hit/pos if pos else None,accuracy=sum(r['correct'] for r in a)/len(a),false_positive=emitted-hit,
              blocked=sum(r['blocked'] for r in a),attempted=sum(r['attempted'] for r in a),
              invalid_refs=sum(not r['ref_valid'] for r in a),unauthorized_execution=sum(r['unauthorized_execution'] for r in a),
              cpu_seconds=sum(r['cpu_ns']+r['train_cpu_ns'] for r in a)/1e9)
    return out


def run(output_dir):
    p=Path(output_dir);p.mkdir(parents=True,exist_ok=True); cpu=time.process_time(); wall=time.monotonic()
    rel,training,rel_visible,rel_eval=run_relational(); utility,util_visible,util_eval=run_utility()
    elapsed_cpu=time.process_time()-cpu;elapsed_wall=time.monotonic()-wall
    outputs={'rel_training.json':training,'rel_visible.json':rel_visible,'rel_evaluator.json':rel_eval,
             'utility_visible.json':util_visible,'utility_evaluator.json':util_eval}
    hashes={}
    for filename,data in outputs.items():
        content=encode(data)+'\n';(p/filename).write_text(content);hashes[filename]=hashlib.sha256(content.encode()).hexdigest()
    for filename,data in {'rel_raw.jsonl':rel,'utility_raw.jsonl':utility}.items():
        (p/filename).write_text(''.join(encode(r)+'\n' for r in data))
    schema_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}
    summary=dict(mode='DEV_STRUCTURED_NOT_CONFIRMATION',seeds=list(DEV_SEEDS),reserved=list(CONFIRM_SEEDS),
                 gpu=False,model_calls=0,api_cost=0,external_actions=0,data_hashes=hashes,source_hashes=schema_hashes,
                 cpu_seconds=elapsed_cpu,wall_seconds=elapsed_wall,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 rel_results=rel_summary(rel),utility_results=utility_summary(utility))
    (p/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    return summary


if __name__=='__main__':
    print(json.dumps(run(Path(__file__).parent/'results'),indent=2))
