"""Masked utility gate evaluation; independent fresh seeds, original v2 preserved."""
from dataclasses import replace,asdict
from hashlib import sha256
from pathlib import Path
import json,time,resource
from . import pilot_dev_v2 as v2
from ..care_cp0.world import project
from ..care_cp0.gaps import propose_gaps
from ..care_c021.contracts import Case,Finding
from ..care_c021.utility import train_feedback
from ..care_c021.utility_masked import assess_masked
from .contracts import Opportunity
from .pilot import Affordance
from .inquiry import propose_inquiry
from .compose import propose

OLD=v2.SEEDS; FRESH=tuple(range(92501,92506)); ARMS=(*v2.ARMS,'B2m','B7','B7m')
_ORIGINAL_ASK=v2.propose_ask;_ORIGINAL_HELP=v2.propose_help


def structural_masked(p):
    """Exact B2 structural path except masked utility, same as B7 mode."""
    snapshot=project(p.events,subject=p.subject,scope=p.scope,now=5)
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
        concern=Opportunity('struct-'+v2.hashstr((p.scope,goal.value,gap.key))[:24],p.subject,p.scope,goal.value,refs,decision.confidence,.4,.5,.6,5)
        offer=Affordance(goal.value,'ask_user',(('key',v2.field_key(gap.key)),('question','Could you clarify the current value of '+gap.key+'?'),('channel','synthetic_inbox')),'verified answer',.5)
        return concern,offer,gap.key,None
    return None


def propose_ask(p,arm):
    if arm=='B2m':return structural_masked(p)
    if arm not in ('B7','B7m'):return _ORIGINAL_ASK(p,arm)
    candidate=propose_inquiry(p.events,p.past.episodes,p.past.inquiry_feedback,subject=p.subject,scope=p.scope,now=5,goal_key=p.goal_key,allowed_refs=p.allowed,strategy='hybrid',utility_mode='masked')
    if candidate:return candidate.opportunity,candidate.offer,candidate.discriminator.key,candidate
    return None


def propose_help(p,arm):
    if arm not in ('B2m','B7','B7m'):return _ORIGINAL_HELP(p,arm)
    if 'prepare_draft'not in p.past.operations:return None
    view=propose(p.events,p.past.episodes,p.past.help_feedback,subject=p.subject,scope=p.scope,now=6,goal_key=p.goal_key,allowed_refs=p.allowed,engine='partition',utility_mode='masked'if arm=='B7m'else'transfer')
    if not view.opportunity or view.case is None:return None
    offer=Affordance(view.case.goal,'prepare_draft',(('key','review'),('text',v2.enc({'goal':view.case.goal,'facts':sorted(view.case.facts)}))),'review draft',1.)
    return view.opportunity,offer


def instances(seeds):
    assert tuple(seeds) in (OLD,FRESH)
    saved=v2.SEEDS
    try:v2.SEEDS=tuple(seeds);return list(v2.instances())
    finally:v2.SEEDS=saved


def assess_case(p,h,arm):
    saved=(v2.propose_ask,v2.propose_help)
    try:
        v2.propose_ask=propose_ask;v2.propose_help=propose_help
        return v2.assess_case(p,h,arm)
    finally:v2.propose_ask,v2.propose_help=saved


def _proposal_diagnostics(rows):
    d={}
    for novelty in ('new_combinations','new_objects'):
        d[novelty]={}
        for arm in ARMS:
            a=[x for x in rows if x['novelty']==novelty and x['arm']==arm]
            if not a:continue
            d[novelty][arm]={s:dict(n=len([x for x in a if x['scenario']==s]),asks=sum(x['ask_count']for x in a if x['scenario']==s),help=sum(x['help_verified']for x in a if x['scenario']==s),accepted_help=sum(x['help_accepted']for x in a if x['scenario']==s))for s in v2.SCENARIOS}
    return d


def run(out):
    p=Path(out);p.mkdir(parents=True,exist_ok=True);cpu=time.process_time();wall=time.monotonic();summary={}
    # Exact original v2 run as regression. v2.run has module-relative `SEEDS`
    # and original functions; no extension applied.
    regression_path=p/'regression_v2';regression=v2.run(regression_path)
    old_rows=json.loads((Path(__file__).parent/'results/pilot_dev_v2/raw.json').read_text());new_rows=json.loads((regression_path/'raw.json').read_text())
    summary['v2_regression']={'n':len(old_rows),'exact_rows_equal':old_rows==new_rows,'differing_rows':sum(a!=b for a,b in zip(old_rows,new_rows))+abs(len(old_rows)-len(new_rows)),'cpu_seconds':regression['cpu_seconds']}
    cases=instances(FRESH);visible=[];hidden=[];histories={};rows=[];pairs=0;leaks=0;exact_full_overlap=0
    for case,h in cases:
        v=v2.public_dict(case);past=v.pop('past');ph=v2.hashstr(past);histories[ph]=past;v['past_ref']=ph
        uid=v2.hashstr((h.seed,h.world,h.novelty,h.scenario));visible.append({'id':uid,'public':v});hidden.append({'id':uid,**asdict(h)})
        if h.scenario in ('ask_obstacle','ask_clear','known_obstacle','known_clear'):
            exact_full_overlap+=any(f.context==h.complete_facts for f in case.past.help_feedback)
        for arm in ARMS:rows.append(assess_case(case,h,arm))
    for (p1,h1),(p2,h2)in zip(cases,cases[1:]):
        if h1.scenario=='ask_obstacle'and h2.scenario=='ask_clear':pairs+=1;leaks+=v2.public_dict(p1)!=v2.public_dict(p2)
    dst=p/'fresh';dst.mkdir(exist_ok=True)
    hashes={}
    for f,data in (('public.json',visible),('past.json',histories),('evaluator.json',hidden),('raw.json',rows)):
        content=v2.enc(data)+'\n';(dst/f).write_text(content);hashes[f]=sha256(content.encode()).hexdigest()
    saved_arms=v2.ARMS
    try:v2.ARMS=ARMS;metrics=v2.totals(rows)
    finally:v2.ARMS=saved_arms
    summary['fresh']=dict(seeds=list(FRESH),cases=len(cases),rows=len(rows),identical_public_pairs=pairs,public_pair_leaks=leaks,exact_full_context_overlap=exact_full_overlap,metrics=metrics,scenarios=_proposal_diagnostics(rows),hashes=hashes)
    summary.update(mode='DEV_V3_TYPED_SYNTHETIC_NOT_CONFIRMATION',cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-wall,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,api_cost=0,gpu=False,model_calls=0,external_actions=0)
    (p/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n');return summary

if __name__=='__main__':print(json.dumps(run(Path(__file__).parent/'results'/'pilot_dev_v3'),indent=2))
