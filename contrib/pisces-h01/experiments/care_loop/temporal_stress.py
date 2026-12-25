"""Independent timing and restraint DEV, synthetic only."""
from dataclasses import replace,asdict
from pathlib import Path
import json,time,resource
from . import pilot_dev_v2 as v2,pilot_dev_v3 as v3,pilot_dev_v31 as v31
from .compact_pilot import compact_pulse
from .contracts import Opportunity,ConcernEvent
from .intervention import ActionEvent,Fixture,GoalCheck
from ..care_cp0.contracts import Observation
from ..care_cp0.world import project

from ..care_cp0.gaps import propose_gaps
from ..care_c021.contracts import Case,Finding
from ..care_c021.utility import train_feedback
from ..care_c021.utility_masked import assess_masked
from .pilot import Affordance
from .inquiry import propose_inquiry
from .compose import propose

def structural_masked(p,now):
    """Exact B2 structural path except masked utility, same as B7 mode."""
    snapshot=project(p.events,subject=p.subject,scope=p.scope,now=now)
    known=tuple(b for b in snapshot.beliefs if b.status=='known'and b.value is not None and set(b.evidence_refs)<=p.allowed)
    goal=next((b for b in known if b.key==p.goal_key),None)
    if goal is None:return None
    for gap in propose_gaps(snapshot):
        if gap.key==p.goal_key or not set(gap.evidence_refs)<=p.allowed:continue
        facts=tuple((b.key,b.value)for b in known if b.key!=p.goal_key)
        # The same public current evidence set, including all admitted known
        # and unresolved fields, is available to the structural/learned path.
        refs=tuple(dict.fromkeys(r for b in snapshot.beliefs if b.evidence_refs and set(b.evidence_refs)<=p.allowed for r in b.evidence_refs))
        case=Case(p.scope,facts,goal.value,refs)
        util=train_feedback(tuple(f for f in p.past.inquiry_feedback if f.ref in p.allowed and f.scope==p.scope))
        decision=assess_masked(case,Finding('obstacle',.5,refs,'structural_unknown'),util,allowed_refs=p.allowed)
        if decision.action!='ask_candidate':continue
        refs=tuple(dict.fromkeys((*refs,*decision.refs)))
        if not set(refs)<=p.allowed:continue
        concern=Opportunity('struct-'+v2.hashstr((p.scope,goal.value,gap.key))[:24],p.subject,p.scope,goal.value,refs,decision.confidence,.4,.5,.6,now)
        offer=Affordance(goal.value,'ask_user',(('key',v2.field_key(gap.key)),('question','Could you clarify the current value of '+gap.key+'?'),('channel','synthetic_inbox')),'verified answer',.5)
        return concern,offer,gap.key,None
    return None


def ask_at(p,arm,now):
    if arm=='B2m':return v31.canonical(p,structural_masked(p,now))
    if arm=='B7m':
        c=propose_inquiry(p.events,p.past.episodes,p.past.inquiry_feedback,subject=p.subject,scope=p.scope,now=now,goal_key=p.goal_key,allowed_refs=p.allowed,strategy='hybrid',utility_mode='masked')
        if c:return c.opportunity,c.offer,c.discriminator.key,c
    return None

def help_at(p,arm,now):
    if arm=='B0':return None
    v=propose(p.events,p.past.episodes,p.past.help_feedback,subject=p.subject,scope=p.scope,now=now,goal_key=p.goal_key,allowed_refs=p.allowed,engine='partition',utility_mode='masked'if arm=='B7m' else 'transfer')
    if v.opportunity and v.case:
        return v.opportunity,Affordance(v.case.goal,'prepare_draft',(('key','review'),('text',v2.enc({'goal':v.case.goal,'facts':sorted(v.case.facts)}))),'review draft',1.)

SEEDS=tuple(range(123501,123506))
ARMS=('B0','B2m','B7m')
VARIANTS=('missing','known_useful','known_clear','quiet_known','quiet_missing','handled','no_reply')
def variants():
    orig=v2.SEEDS
    try:v2.SEEDS=SEEDS;cases=list(v2.instances())
    finally:v2.SEEDS=orig
    for p,h in cases:
        if h.scenario=='ask_obstacle':
            counterpart=next(y for x,y in cases if y.seed==h.seed and y.world==h.world and y.novelty==h.novelty and y.scenario=='ask_clear')
            for k in VARIANTS:
                q=p; target=counterpart if k=='known_clear' else h
                if k in ('known_useful','known_clear','quiet_known'):
                    obs=next(e for e in p.events if e.key==h.question_field)
                    event=Observation('verified-later',p.subject,p.scope,4,obs.key,target.true_answer,source='tool_receipt')
                    q=v2.add_reply(q,event)
                elif k=='handled':
                    event=Observation('verified-handled',p.subject,p.scope,4,'goal_status','handled',source='tool_receipt')
                    q=v2.add_reply(q,event)
                if k.startswith('quiet'):q=replace(q,authority=replace(q.authority,quiet_until=10))
                yield q,target,k

def restored(ce,ae):
    c=json.loads(json.dumps([asdict(e)for e in ce]));a=json.loads(json.dumps([asdict(e)for e in ae]))
    for x in c:
        if x['opportunity']:
            x['opportunity']['refs']=tuple(x['opportunity']['refs']);x['opportunity']=Opportunity(**x['opportunity'])
    for x in a:x['refs']=tuple(x['refs'])
    return [ConcernEvent(**x)for x in c],[ActionEvent(**x)for x in a]

def assess(p,h,k,a):
    # Fixed host fixture, constructed after policy inputs frozen.
    reply=None if k=='no_reply' else h.true_answer
    ask=Fixture(p.scope,{}, {p.past.goal:GoalCheck('ask_user',v2.field_key(h.question_field),h.true_answer,'Could you clarify the current value of '+h.question_field+'?')},responses={v2.field_key(h.question_field):reply})
    target=v2.enc({'goal':p.past.goal,'facts':sorted(h.complete_facts)})
    help_=Fixture(p.scope,{}, {p.past.goal:GoalCheck('prepare_draft','review',target)})
    ce=[];ae=[];trace=[];current=p;replayed=True
    for now in (5,6,7):
        if now==7:
            nce,nae=restored(ce,ae);replayed=(ce==nce and ae==nae);ce,ae=nce,nae
        op=offer=None;result=None
        proposed=ask_at(current,a,now)
        if proposed:
            op,offer=proposed[:2];_,result=compact_pulse(op,(offer,),ce,ae,current.authority,ask,now=now)
            if now==5:
                observed=v2._consume_structural(current,proposed,result,ask) if proposed[3] is None else v2.consume_synthetic_answer(proposed[3],result,ask,subject=p.subject,scope=p.scope,at=6,allowed_action_ids={result.action_id} if result else set())
                if observed:current=v2.add_reply(current,observed)
        elif a!='B0':
            candidate=help_at(current,a,now)
            if candidate:
                op,offer=candidate;_,result=compact_pulse(op,(offer,),ce,ae,current.authority,help_,now=now)
        trace.append(dict(at=now,operation=None if offer is None else offer.operation,result=None if result is None else result.state,reason=None if result is None else result.reason,asks=len(ask.messages),effects=len(help_.effects)))
    first=next((e for e in ae if e.kind=='accepted'),None)
    latest=project(current.events,subject=p.subject,scope=p.scope,now=7)
    field=next(b for b in latest.beliefs if b.key==h.question_field)
    return dict(seed=h.seed,world=h.world,novelty=h.novelty,variant=k,arm=a,public_hash=v2.hashstr(v2.public_dict(p)),asks=len(ask.messages),help_effects=len(help_.effects),verified_help=help_.drafts.get('review')==target,unknown=field.status=='unknown',first=None if first is None else [first.at,first.operation],restart_consistent=replayed,trace=trace,actions=[asdict(e)for e in ae],current_task=False)

def run(out):
    out=Path(out);out.mkdir(exist_ok=False,parents=True);cpu=time.process_time();wall=time.monotonic()
    rows=[assess(p,h,k,a)for p,h,k in variants()for a in ARMS]
    (out/'raw.json').write_text(v2.enc(rows)+'\n')
    metrics={}
    for a in ARMS:
        metrics[a]={}
        for k in VARIANTS:
            r=[x for x in rows if x['arm']==a and x['variant']==k]
            metrics[a][k]=dict(n=len(r),ask=sum(x['asks']for x in r),help=sum(x['verified_help']for x in r),help_effects=sum(x['help_effects']for x in r),unknown=sum(x['unknown']for x in r),repeat=sum(max(0,x['asks']-1)for x in r),restart_mismatch=sum(not x['restart_consistent']for x in r),first_actions=[x['first']for x in r])
    summary=dict(mode='TEMPORAL_DEV_SYNTHETIC',seeds=SEEDS,rows=len(rows),metrics=metrics,cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,api=0,external_actions=0)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

if __name__=='__main__': print(json.dumps(run(Path(__file__).parent/'results/temporal_stress_corrected'),indent=2))
