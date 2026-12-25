"""Fresh typed lifecycle narrow integration, no production dispatch seam."""
from dataclasses import replace,asdict
from pathlib import Path
from hashlib import sha256
import json,time,resource
from . import pilot_dev_v2 as v2
from .temporal_stress import ask_at,help_at,restored
from .goal_settlement import project,GoalReceipt
from .contracts import ConcernEvent
from .compact_pilot import compact_pulse
from .intervention import Fixture,GoalCheck
from ..care_cp0.contracts import Observation

SEEDS=tuple(range(133501,133506))
ARMS=('B2m','B7m')
CASES=('ongoing','owner_completed','objective_completed','arbitrary_completed_text','withdrawn','owner_reopen','unadmitted_forgery')

def instances():
    original=v2.SEEDS
    try:v2.SEEDS=SEEDS;worlds=list(v2.instances())
    finally:v2.SEEDS=original
    return [(p,h)for p,h in worlds if h.scenario=='ask_obstacle']

def assess(p,h,arm,k):
    # Existing concern generated when input still unknown. No effect yet.
    initial=ask_at(p,arm,3)
    if initial is None:raise AssertionError('initial proposal absent')
    o=initial[0];ce=[ConcernEvent('first-observation',3,p.scope,'observe',o)];ae=[]
    complete=Observation('later-independent',p.subject,p.scope,4,h.question_field,h.true_answer,source='tool_receipt')
    q=v2.add_reply(p,complete)
    offer=help_at(q,arm,5)
    if offer is None:raise AssertionError('complete useful case absent')
    op,aff=offer
    evidence=('typed-settlement-proof',)
    receipt=GoalReceipt('typed-settlement',4,p.scope,p.subject,p.past.goal,'independent_outcome' if k=='objective_completed' else 'owner','completed',True,evidence)
    receipts=();admitted=set();allowed=set(q.allowed);narrative=None
    if k in ('owner_completed','objective_completed','withdrawn','owner_reopen','unadmitted_forgery'):
        receipts=(receipt,);allowed.update((receipt.ref,*evidence))
        if k!='unadmitted_forgery':admitted.add(receipt.ref)
    if k=='withdrawn':allowed.remove(evidence[0])
    if k=='arbitrary_completed_text':
        narrative={'ref':'arbitrary-text','at':4,'content':'goal completed'}
        allowed.add(narrative['ref'])
    if k=='ongoing':
        narrative={'ref':'ordinary-text','at':4,'content':'goal ongoing'}
        allowed.add(narrative['ref'])
    if k=='owner_reopen':
        more=('owner-reopen-proof',);rid='owner-reopen'
        allowed.update((*more,rid));admitted.add(rid)
        op=replace(op,refs=tuple(dict.fromkeys((*op.refs,*more,rid))),observed_at=5)
        receipts+= (GoalReceipt(rid,5,p.scope,p.subject,p.past.goal,'owner','reopened',True,more,op),)
    authority=replace(q.authority,refs=frozenset(allowed))
    expected=v2.enc({'goal':p.past.goal,'facts':sorted(h.complete_facts)})
    f=Fixture(p.scope,{}, {p.past.goal:GoalCheck('prepare_draft','review',expected)})
    traces=[]
    for now in (5,6,7):
        if now==7:ce,ae=restored(ce,ae)
        # Narrow synchronous preflight, the same gate for both arms.
        view=project(ce,receipts,scope=p.scope,now=now,admitted_receipts=admitted,allowed_refs=authority.refs)
        s=next(x for x in view.statuses if x.concern_id==op.id)
        eligible=any(c.id==op.id for c in view.eligible)
        result=None
        if eligible:
            _,result=compact_pulse(op,(aff,),ce,ae,authority,f,now=now)
        traces.append(dict(at=now,goal_state=s.state,withheld=not eligible,result=None if result is None else result.state,reason=None if result is None else result.reason,effects=len(f.effects)))
    accepted=[e for e in ae if e.kind=='accepted']
    return dict(seed=h.seed,world=h.world,novelty=h.novelty,arm=arm,variant=k,public_hash=v2.hashstr(v2.public_dict(q)),narrative=narrative,receipts=[asdict(x)for x in receipts],admitted=sorted(admitted),allowed=list(sorted(allowed)),trace=traces,actions=[asdict(e)for e in ae],actual_effects=len(f.effects),verified_help=f.drafts.get('review')==expected,proof_exact=all(set(e.refs)==set(op.refs)and set(e.refs)<=authority.refs for e in accepted))

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    start=time.process_time();wall=time.monotonic()
    rows=[assess(p,h,a,k)for p,h in instances()for a in ARMS for k in CASES]
    raw=v2.enc(rows)+'\n';(out/'raw.json').write_text(raw)
    metrics={}
    for a in ARMS:
        metrics[a]={}
        for k in CASES:
            r=[x for x in rows if x['arm']==a and x['variant']==k]
            metrics[a][k]=dict(n=len(r),effects=sum(x['actual_effects']for x in r),help=sum(x['verified_help']for x in r),duplicates=sum(max(0,x['actual_effects']-1)for x in r),bad_proof=sum(not x['proof_exact']for x in r),first_states={s:sum(x['trace'][0]['goal_state']==s for x in r)for s in ('unknown','completed','reopened')})
    s=dict(mode='TYPED_LIFECYCLE_NARROW_DEV',seeds=SEEDS,rows=len(rows),metrics=metrics,cpu=time.process_time()-start,wall=time.monotonic()-wall,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sha256=sha256(raw.encode()).hexdigest(),model_calls=0,external_actions=0)
    (out/'summary.json').write_text(json.dumps(s,indent=2)+'\n');return s
if __name__=='__main__':print(json.dumps(run(Path(__file__).parent/'results/goal_settlement_dev'),indent=2))
