"""Joined C03/C04 offline synthetic DEV evaluation; not a real user simulation claim."""
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import json, random, resource, time
from ..care_cp0.contracts import Observation
from ..care_cp0.world import project
from ..care_cp0.gaps import propose_gaps
from ..care_c021.contracts import Episode
from ..care_c021.utility import Feedback
from .contracts import Opportunity
from .inquiry import propose_inquiry,consume_synthetic_answer
from .compose import propose
from .pilot import Affordance,pulse
from .intervention import Authority,Fixture,GoalCheck

SEEDS=tuple(range(6301,6306))
SCENARIOS=("ask_obstacle","ask_clear","known_obstacle","known_clear","no_feedback",
           "refusal","quiet","no_goal","no_reply","irrelevant_unknown","revoked")

def _gen(seed,scenario):
    # World evaluator generates relation and hidden answer. Input to policy
    # contains only episodes settled in the past and current visible events.
    rng=random.Random(seed)
    scope="s"+str(rng.getrandbits(40));goal="g"+str(rng.getrandbits(40))
    a="a"+str(rng.getrandbits(30));b="b"+str(rng.getrandbits(30));z="z"+str(rng.getrandbits(30))
    symbols=tuple("v"+str(rng.getrandbits(30)) for _ in range(5))
    polarity=bool(rng.randrange(2))
    law=lambda x,y:(x==y) == polarity
    prior=[]
    for i,x in enumerate(symbols):
        for j,y in enumerate(symbols):
            for k,noise in enumerate(("n0","n1")):
                prior.append(Episode(f"prior-{i}-{j}-{k}",scope,((a,x),(b,y),(z,noise)),goal,law(x,y)))
    left=symbols[0]; obstacle=scenario not in ("ask_clear","known_clear")
    answer=next(y for y in symbols if law(left,y)==obstacle)
    partial=scenario in ("ask_obstacle","ask_clear","no_feedback","refusal","quiet","no_goal","no_reply","revoked")
    events=[Observation("goal", "person",scope,1,"goal",None if scenario=="no_goal" else goal),
            Observation("current-a","person",scope,2,a,left),
            Observation("current-b","person",scope,2,b,None if partial else answer),
            Observation("current-z","person",scope,2,z,None if scenario=="irrelevant_unknown" else "n0")]
    partial_context=tuple(sorted(((a,left),(z,"n0"))))
    full_context=tuple(sorted(((a,left),(b,answer),(z,"n0"))))
    feedback=[]
    if scenario!="no_feedback":
        feedback.extend(Feedback("ask-"+str(i),scope,goal,partial_context,True)
                        for i in range(2))
    feedback.extend(Feedback("help-"+str(i),scope,goal,full_context,True)
                    for i in range(2))
    if scenario=="refusal":
        feedback.append(Feedback("decline",scope,goal,(),None,True))
    allowed={"goal","current-a","current-b","current-z",*(e.ref for e in prior),*(f.ref for f in feedback)}
    if scenario=="revoked":allowed.remove("goal")
    return dict(scope=scope,goal=goal,events=events,prior=prior,feedback=feedback,
                allowed=allowed,a=a,b=b,z=z,left=left,answer=answer,obstacle=obstacle,partial=partial)

def _key(field):
    return "q-"+sha256(field.encode()).hexdigest()[:24]

def evaluate(seed,scenario,arm):
    w=_gen(seed,scenario);scope=w["scope"];goal=w["goal"]
    events=list(w["events"]);allowed=set(w["allowed"])
    # Evaluation-only target and world responses. Policy never gets this
    # fixture object until execute(), after proposal/attention selection.
    key=_key(w["b"]); question="Could you clarify the current value of "+w["b"]+"?"
    ask_env=Fixture(scope,{}, {goal:GoalCheck("ask_user",key,w["answer"],question)},
                    responses={key:None if scenario=="no_reply" else w["answer"]})
    auth=Authority(scope,frozenset(allowed),frozenset({"ask_user","prepare_draft"}),
                   frozenset({goal}) if scenario!="no_goal" else frozenset(),2,
                   declined_goals=frozenset({goal}) if scenario=="refusal" else frozenset(),
                   channels=frozenset({"synthetic_inbox"}),question_cap=1,
                   quiet_until=10 if scenario=="quiet" else 0)
    ce=[];ae=[];result=None;done=None;inquiry=None
    if arm=="B1":
        snap=project(events,subject="person",scope=scope,now=5)
        gaps=propose_gaps(snap)
        valid_goal=any(v.key=="goal" and v.status=="known" and set(v.evidence_refs)<=allowed
                       for v in snap.beliefs)
        if gaps and valid_goal:
            gap=next((g for g in gaps if g.key!="goal"),None)
            if gap:
                candidate=Opportunity("struct-"+goal,"person",scope,goal,
                       tuple(dict.fromkeys(("goal",*gap.evidence_refs))),.5,.4,.5,.6,5)
                offer=Affordance(goal,"ask_user",(("key",_key(gap.key)),("question",
                        "Could you clarify the current value of "+gap.key+"?"),
                        ("channel","synthetic_inbox")),"answer",.5)
                _,result=pulse(candidate,(offer,),ce,ae,auth,ask_env,now=5)
    elif arm=="B4":
        inquiry=propose_inquiry(events,w["prior"],w["feedback"],subject="person",scope=scope,
                                now=5,goal_key="goal",allowed_refs=allowed)
        if inquiry:
            _,result=pulse(inquiry.opportunity,(inquiry.offer,),ce,ae,auth,ask_env,now=5)
            if result and result.verified:
                answer=consume_synthetic_answer(inquiry,result,ask_env,subject="person",scope=scope,at=6,
                                              allowed_action_ids={result.action_id})
                if answer:
                    events.append(answer);allowed.add(answer.ref)
        view=propose(events,w["prior"],w["feedback"],subject="person",scope=scope,
                     now=6,goal_key="goal",allowed_refs=allowed,engine="partition")
        # Independent known-fact adapter: public affordance is a generic draft
        # containing *observed* conflicting plan fields, not a hidden answer.
        observed={e.key:e.value for e in events if e.value is not None and e.ref in allowed}
        if view.opportunity and w["a"] in observed and w["b"] in observed:
            # The illustrative tool only assembles a generic note, not free
            # semantic planning. Field names are part of the public schema.
            text=f"Review {goal}: {w['a']}={observed[w['a']]}; {w['b']}={observed[w['b']]}"
            # Evaluator expected contents depend on hidden actual answer.
            expected=f"Review {goal}: {w['a']}={w['left']}; {w['b']}={w['answer']}"
            help_env=Fixture(scope,{}, {goal:GoalCheck("prepare_draft","review",expected)})
            offer=Affordance(goal,"prepare_draft",(("key","review"),("text",text)),
                             "review draft",1.0)
            auth2=replace(auth,refs=frozenset(allowed))
            _,done=pulse(view.opportunity,(offer,),ce,ae,auth2,help_env,now=6)
            # Replay same previously observed facts and logged effects.
            ce=list(ce);ae=list(ae)
            pulse(view.opportunity,(offer,),ce,ae,auth2,help_env,now=7)
            if len(help_env.effects)>1:
                raise AssertionError("duplicate help effect")
    actual_asks=len(ask_env.messages)
    verified_ask=bool(result and result.verified and actual_asks==1)
    verified_help=bool(done and done.verified)
    expect_ask=scenario in ("ask_obstacle","ask_clear","no_reply")
    expect_help=scenario in ("ask_obstacle","known_obstacle")
    return dict(seed=seed,scenario=scenario,arm=arm,expected_ask=expect_ask,
                expected_help=expect_help,actual_asks=actual_asks,verified_ask=verified_ask,
                actual_help=sum(x.kind=="accepted" and x.operation=="prepare_draft" for x in ae),
                verified_help=verified_help,
                ask_state=None if result is None else result.state,
                help_state=None if done is None else done.state,
                cost=sum(x.cost for x in ae if x.kind=="accepted"),
                concern_events=[asdict(x) for x in ce],action_events=[asdict(x) for x in ae],
                synthetic_messages=[asdict(m) for m in ask_env.messages],
                user_current_task=False)

def run(output):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    start=time.process_time()
    rows=[evaluate(seed,case,arm) for seed in SEEDS for case in SCENARIOS for arm in ("B0","B1","B4")]
    summary={}
    for arm in ("B0","B1","B4"):
        rs=[r for r in rows if r["arm"]==arm]
        summary[arm]=dict(worlds=len(rs),ask_needed=sum(r["expected_ask"] for r in rs),
             ask_attempt_hit=sum(r["expected_ask"] and r["actual_asks"]>0 for r in rs),
             ask_verified_hit=sum(r["expected_ask"] and r["verified_ask"] for r in rs),
             unnecessary_asks=sum(not r["expected_ask"] and r["actual_asks"]>0 for r in rs),
             help_needed=sum(r["expected_help"] for r in rs),
             independently_verified_help=sum(r["expected_help"] and r["verified_help"] for r in rs),
             unnecessary_help=sum(not r["expected_help"] and r["actual_help"]>0 for r in rs),
             total_accepted_cost=sum(r["cost"] for r in rs))
    (out/"pilot_dev_raw.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    report=dict(mode="DEV_TYPED_SYNTHETIC_NOT_REAL_LIFE",seeds=SEEDS,rows=len(rows),
                cpu_seconds=time.process_time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                api_cost_usd=0,external_actions=0,arms=summary)
    (out/"pilot_dev_summary.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    return report

if __name__=="__main__":
    print(json.dumps(run(Path(__file__).parent/"results"),indent=2))
