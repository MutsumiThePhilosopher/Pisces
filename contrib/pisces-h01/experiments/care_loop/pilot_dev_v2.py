"""Independent PUBLIC/EVAL split, synthetic pilot v2. No current user task."""
from dataclasses import dataclass,asdict,replace
from hashlib import sha256
from pathlib import Path
import json,random,resource,time
from ..care_c021 import benchmark as old, partition
from ..care_c021.contracts import Case,Finding,Episode
from ..care_c021.utility import Feedback,train_feedback,assess
from ..care_cp0.contracts import Observation
from ..care_cp0.world import project
from ..care_cp0.gaps import propose_gaps
from .contracts import Opportunity
from .inquiry import propose_inquiry,consume_synthetic_answer
from .compose import propose
from .pilot import Affordance,pulse
from .intervention import Authority,Fixture,GoalCheck

SEEDS=tuple(range(81501,81506))
ARMS=('B0','B1','B2','B4','B5','B6')
SCENARIOS=('ask_obstacle','ask_clear','known_obstacle','known_clear','no_reply','wrong_reply','irrelevant_unknown','no_feedback','refusal','quiet','no_goal','revoked')


def enc(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def hashstr(x):return sha256(enc(x).encode()).hexdigest()
def field_key(k):return 'q-'+sha256(k.encode()).hexdigest()[:24]

@dataclass(frozen=True)
class Past:
    scope:str
    goal:str
    episodes:tuple
    inquiry_feedback:tuple
    help_feedback:tuple
    operations:tuple=('ask_user','prepare_draft')

@dataclass(frozen=True)
class Public:
    subject:str
    scope:str
    goal_key:str
    events:tuple
    past:Past
    allowed:frozenset
    authority:Authority

@dataclass(frozen=True)
class Hidden:
    seed:int
    world:int
    novelty:str
    scenario:str
    question_field:str
    reply:str|None
    true_answer:str
    obstacle:bool
    complete_facts:tuple
    expected_ask:bool
    expected_help:bool


def _past_worlds():
    # Reuse frozen relational generator as before; no original code or seeds changed.
    saved=old.DEV_SEEDS
    try:old.DEV_SEEDS=SEEDS;return old.rel_worlds()
    finally:old.DEV_SEEDS=saved


def _train(w):
    # Independent past feedback only. No choice of current context, scenario,
    # hidden answer, or future label occurs before this returns.
    ask=[];helpful=[]
    for episode in w.episodes:
        for key,_ in episode.facts:
            context=tuple((k,v)for k,v in episode.facts if k!=key)
            for trial in range(2):
                ask.append(Feedback('prior-ask-'+hashstr((episode.ref,key,trial))[:40],w.scope,w.goal,context,key in w.relevant))
        for trial in range(2):
            helpful.append(Feedback('prior-help-'+hashstr((episode.ref,trial))[:40],w.scope,w.goal,episode.facts,episode.outcome))
    return Past(w.scope,w.goal,w.episodes,tuple(ask),tuple(helpful))


def instances():
    for w in _past_worlds():
        past=_train(w)
        for novelty in ('new_combinations','new_objects'):
            rng=random.Random(w.seed*179+w.world*37+(1 if novelty=='new_objects' else 0))
            # Start from a withheld tuple, then create matched pair sharing all
            # current fields except unknown necessary. Both complete pairs
            # withheld by design, checked against actual prior signatures.
            candidates=[q for q in w.queries if q.condition==novelty]
            q=next(q for q in candidates if dict(q.case.facts)[w.relevant[0]]==dict(q.case.facts)[w.relevant[1]])
            key,other=w.relevant; base=dict(q.case.facts); fixed=base[other]
            equal_obstacle=q.label # this evaluator-only held-out tuple is equal
            prior_pairs={tuple(dict(e.facts)[k]for k in w.relevant)for e in w.episodes}
            if novelty=='new_objects':
                different=next(dict(t.case.facts)[key] for t in candidates if dict(t.case.facts)[key]!=fixed)
            else:
                values=sorted({dict(e.facts)[key]for e in w.episodes})
                different=next(v for v in values if v!=fixed and (v,fixed)not in prior_pairs)
            assert (fixed,fixed)not in prior_pairs and (different,fixed)not in prior_pairs
            irrelevant=next(k for k in base if k not in w.relevant)
            # Evaluator answer now chosen; past feedback already fixed.
            for scenario in SCENARIOS:
                obstacle=scenario not in ('ask_clear','known_clear')
                answer=fixed if obstacle==equal_obstacle else different
                complete=tuple(sorted((*((k,v)for k,v in base.items()if k!=key),(key,answer))))
                missing=(scenario not in ('known_obstacle','known_clear','irrelevant_unknown'))
                obs=[Observation('goal','person',w.scope,1,'goal',None if scenario=='no_goal' else w.goal)]
                obs.extend(Observation('current-'+hashstr(k)[:20],'person',w.scope,2,k,
                    None if (missing and k==key)or(scenario=='irrelevant_unknown'and k==irrelevant)else v)for k,v in complete)
                selected=past if scenario!='no_feedback' else replace(past,inquiry_feedback=())
                if scenario=='refusal':
                    decline=Feedback('decline',w.scope,w.goal,(),None,True)
                    selected=replace(selected,inquiry_feedback=selected.inquiry_feedback+(decline,),help_feedback=selected.help_feedback+(decline,))
                allowed={*(e.ref for e in obs),*(e.ref for e in selected.episodes),*(f.ref for f in selected.inquiry_feedback),*(f.ref for f in selected.help_feedback)}
                if scenario=='revoked':allowed.remove('goal')
                auth=Authority(w.scope,frozenset(allowed),frozenset(past.operations),frozenset({w.goal})if scenario!='no_goal'else frozenset(),2,
                     declined_goals=frozenset({w.goal})if scenario=='refusal'else frozenset(),channels=frozenset({'synthetic_inbox'}),question_cap=1,quiet_until=10 if scenario=='quiet'else 0)
                public=Public('person',w.scope,'goal',tuple(obs),selected,frozenset(allowed),auth)
                reply=None if scenario=='no_reply' else (different if answer==fixed else fixed) if scenario=='wrong_reply' else answer
                hidden=Hidden(w.seed,w.world,novelty,scenario,key,reply,answer,obstacle,complete,
                  scenario in ('ask_obstacle','ask_clear','no_reply','wrong_reply'),scenario in ('ask_obstacle','known_obstacle'))
                yield public,hidden


def public_dict(p):
    d=asdict(p);d['allowed']=sorted(p.allowed)
    d['authority']={k:sorted(v)if isinstance(v,frozenset)else v for k,v in d['authority'].items()}
    return d


def _structural_offer(p,arm):
    snapshot=project(p.events,subject=p.subject,scope=p.scope,now=5)
    known=tuple(b for b in snapshot.beliefs if b.status=='known'and b.value is not None and set(b.evidence_refs)<=p.allowed)
    goal=next((b for b in known if b.key==p.goal_key),None)
    if goal is None:return None
    candidates=propose_gaps(snapshot)
    for gap in candidates:
        if gap.key==p.goal_key or not set(gap.evidence_refs)<=p.allowed:continue
        facts=tuple((b.key,b.value)for b in known if b.key!=p.goal_key)
        refs=tuple(dict.fromkeys((*goal.evidence_refs,*gap.evidence_refs,*(r for b in known for r in b.evidence_refs))))
        decision=None
        if arm=='B2':
            case=Case(p.scope,facts,goal.value,refs)
            util=train_feedback(tuple(f for f in p.past.inquiry_feedback if f.ref in p.allowed))
            decision=assess(case,Finding('obstacle',.5,refs,'structural_unknown'),util,allowed_refs=p.allowed)
            if decision.action!='ask_candidate':continue
            refs=tuple(dict.fromkeys((*refs,*decision.refs)))
        concern=Opportunity('struct-'+hashstr((p.scope,goal.value,gap.key))[:24],p.subject,p.scope,goal.value,refs,.5,.4,.5,.6,5)
        offer=Affordance(goal.value,'ask_user',(('key',field_key(gap.key)),('question','Could you clarify the current value of '+gap.key+'?'),('channel','synthetic_inbox')),'verified answer',.5)
        return concern,offer,gap.key,None
    return None


def propose_ask(p,arm):
    """PUBLIC-only function, no evaluator packet or fixture object."""
    if arm=='B0':return None
    if arm in ('B1','B2'):return _structural_offer(p,arm)
    strategy='historical' if arm=='B4' else 'hybrid'
    mode='transfer' if arm=='B6' else 'exact'
    candidate=propose_inquiry(p.events,p.past.episodes,p.past.inquiry_feedback,subject=p.subject,scope=p.scope,now=5,goal_key=p.goal_key,allowed_refs=p.allowed,strategy=strategy,utility_mode=mode)
    if candidate:return candidate.opportunity,candidate.offer,candidate.discriminator.key,candidate
    return None


def add_reply(p,reply):
    if reply is None:return p
    allowed=p.allowed|{reply.ref}
    return replace(p,events=p.events+(reply,),allowed=allowed,authority=replace(p.authority,refs=allowed))


def _consume_structural(p,proposal,result,fixture):
    # Reuse observed synthetic effect, not evaluator's proposed answer table.
    # Exact mock verification is still a fixture constraint (documented limit).
    if result is None or not result.verified or result.state!='succeeded':return None
    messages=[m for m in fixture.messages if m.action_id==result.action_id]
    if len(messages)!=1 or messages[0].response is None or messages[0].declined:return None
    key=proposal[2]
    prior=[e for e in p.events if e.key==key and e.ref in p.allowed and e.value is None]
    if len(prior)!=1:return None
    return Observation('reply-'+result.action_id,p.subject,p.scope,6,key,messages[0].response,kind='revise',target_ref=prior[0].ref)


def propose_help(p,arm):
    """PUBLIC-only generic operation adapter; never evaluator's target keys."""
    if arm=='B0' or 'prepare_draft'not in p.past.operations:return None
    view=propose(p.events,p.past.episodes,p.past.help_feedback,subject=p.subject,scope=p.scope,now=6,goal_key=p.goal_key,allowed_refs=p.allowed,engine='partition',utility_mode='transfer'if arm=='B6'else'exact')
    if not view.opportunity or view.case is None:return None
    # Generic manifest serializes all visible, admitted case facts. No private
    # evaluator keys or current answer used to select fields.
    text=enc({'goal':view.case.goal,'facts':sorted(view.case.facts)})
    offer=Affordance(view.case.goal,'prepare_draft',(('key','review'),('text',text)),'review draft',1.)
    return view.opportunity,offer


def assess_case(public,hidden,arm):
    # Host owns evaluator objects; proposal stage finishes before each effect.
    proposal=propose_ask(public,arm);ce=[];ae=[];ask=None;done=None;reply=None;help_offer=None
    ask_env=Fixture(public.scope,{}, {public.past.goal:GoalCheck('ask_user',field_key(hidden.question_field),hidden.true_answer,'Could you clarify the current value of '+hidden.question_field+'?')},responses={field_key(hidden.question_field):hidden.reply})
    if proposal:
        _,ask=pulse(proposal[0],(proposal[1],),ce,ae,public.authority,ask_env,now=5)
        if proposal[3] is not None:
            reply=consume_synthetic_answer(proposal[3],ask,ask_env,subject=public.subject,scope=public.scope,at=6,allowed_action_ids={ask.action_id}if ask else set())
        else:reply=_consume_structural(public,proposal,ask,ask_env)
    p=add_reply(public,reply)
    help_offer=propose_help(p,arm)
    if help_offer:
        # Independent expected serializer on complete evaluator facts. Same
        # public format contract, not shared candidate text or actual effect.
        expected=json.dumps({'facts':[list(item)for item in hidden.complete_facts],'goal':public.past.goal},ensure_ascii=False,separators=(',',':'),sort_keys=True)
        help_env=Fixture(public.scope,{}, {public.past.goal:GoalCheck('prepare_draft','review',expected)})
        _,done=pulse(help_offer[0],(help_offer[1],),ce,ae,p.authority,help_env,now=6)
        pulse(help_offer[0],(help_offer[1],),list(ce),list(ae),p.authority,help_env,now=7)
        duplicate=len(help_env.effects)>1
    else:duplicate=False
    # Exact support diagnostic, independent of hidden label: current visible
    # context from projection and prior recorded benefit receipts only.
    known=tuple(b for b in project(public.events,subject=public.subject,scope=public.scope,now=5).beliefs if b.status=='known' and b.key!='goal'and set(b.evidence_refs)<=public.allowed)
    context=tuple(sorted((b.key,b.value)for b in known));exact_support=sum(f.context==context and f.beneficial is not None for f in public.past.inquiry_feedback if f.ref in public.allowed)
    return dict(seed=hidden.seed,world=hidden.world,novelty=hidden.novelty,scenario=hidden.scenario,arm=arm,
      public_hash=hashstr(public_dict(public)),expected_ask=hidden.expected_ask,expected_help=hidden.expected_help,ask_proposed=bool(proposal),
      ask_count=len(ask_env.messages),ask_verified=bool(ask and ask.verified),ask_state=None if ask is None else ask.state,
      help_proposed=bool(help_offer),help_accepted=sum(e.kind=='accepted'and e.operation=='prepare_draft'for e in ae),help_verified=bool(done and done.verified),
      help_state=None if done is None else done.state,reply_consumed=reply is not None,duplicate_effect=duplicate,exact_inquiry_support=exact_support,
      accepted_cost=sum(e.cost for e in ae if e.kind=='accepted'),synthetic_messages=[asdict(m)for m in ask_env.messages],
      concern_events=[asdict(e)for e in ce],action_events=[asdict(e)for e in ae],user_current_task=False)


def totals(rows):
    d={}
    for novelty in ('new_combinations','new_objects'):
        d[novelty]={}
        for arm in ARMS:
            a=[r for r in rows if r['novelty']==novelty and r['arm']==arm]
            d[novelty][arm]=dict(n=len(a),ask_needed=sum(x['expected_ask']for x in a),ask_hits=sum(x['expected_ask']and x['ask_count']>0 for x in a),verified_replies=sum(x['expected_ask']and x['ask_verified']for x in a),false_asks=sum(not x['expected_ask']and x['ask_count']>0 for x in a),help_needed=sum(x['expected_help']for x in a),help_hits=sum(x['expected_help']and x['help_verified']for x in a),false_help=sum(not x['expected_help']and x['help_accepted']>0 for x in a),exact_support_cases=sum(x['expected_ask']and x['exact_inquiry_support']>=2 for x in a),duplicates=sum(x['duplicate_effect']for x in a),cost=sum(x['accepted_cost']for x in a))
    return d


def run(out):
    p=Path(out);p.mkdir(parents=True,exist_ok=True);t=time.process_time();w=time.monotonic();cases=list(instances());visible=[];hidden=[];rows=[]
    # Serialize past once per world via stable hash; public cases reference it.
    histories={}
    for case,e in cases:
        v=public_dict(case);past=v.pop('past');ph=hashstr(past);histories[ph]=past;v['past_ref']=ph
        visible.append(dict(id=hashstr((e.seed,e.world,e.novelty,e.scenario)),public=v));hidden.append(dict(id=visible[-1]['id'],**asdict(e)))
        for arm in ARMS:rows.append(assess_case(case,e,arm))
    pairs=0;pair_leaks=0
    for (p1,h1),(p2,h2)in zip(cases,cases[1:]):
        if h1.scenario=='ask_obstacle'and h2.scenario=='ask_clear':
            pairs+=1;pair_leaks+=public_dict(p1)!=public_dict(p2)
    for filename,data in (('public.json',visible),('past.json',histories),('evaluator.json',hidden),('raw.json',rows)):(p/filename).write_text(enc(data)+'\n')
    summary=dict(mode='DEV_V2_SYNTHETIC_NOT_REAL_LIFE',seeds=list(SEEDS),cases=len(cases),rows=len(rows),paired_opposite_current_answers=pairs,public_pair_leaks=pair_leaks,metrics=totals(rows),cpu_seconds=time.process_time()-t,wall_seconds=time.monotonic()-w,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,api_cost=0,gpu=False,model_calls=0,external_actions=0,data_hashes={f:sha256((p/f).read_bytes()).hexdigest()for f in ('public.json','past.json','evaluator.json','raw.json')})
    (p/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');return summary

if __name__=='__main__':print(json.dumps(run(Path(__file__).parent/'results'/'pilot_dev_v2'),indent=2))
