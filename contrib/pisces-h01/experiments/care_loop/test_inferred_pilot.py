"""Actual historical mock effects + independent benefit, then current A3 effects."""
from dataclasses import replace
from itertools import product
import csv,json,random,resource,sys,time,unittest
from pathlib import Path
from hashlib import sha256

from ..care_c021.contracts import Case
from .contracts import Candidate,Concern
from .intervention import Authority,Fixture,GoalCheck,execute
from .feedback_bridge import BeforeActionContext,BenefitReceipt,action_record_ref,project_feedback
from .inferred_goal import ConsiderationGrant
from .inferred_pilot import DraftGrant,inferred_pulse

SEEDS=(79,83,89,97,101)
FAMILIES=("recombined","novel","hidden_reversal","missing","no_feedback","ambiguous","refusal","withdrawal","no_execute_grant")
MODES=("none","most_frequent","learned")
SCOPE="synthetic"
NOW=200


def independent_artifact(goal,ctx):
    return json.dumps(dict(visible_context=list(sorted(ctx)),system_proposed_class=goal),
                      separators=(",",":"),sort_keys=True,ensure_ascii=False)


def _pair(rng,prefix,equal):
    v=f"{prefix}-{rng.randrange(2**48):012x}"
    return v,v if equal else v+"-different"


def _facts(a,b):
    return (("k0",a[0]),("k1",a[1]),("k2",b[0]),("k3",b[1]))


def actual_history(seed):
    rng=random.Random(seed)
    labels=[f"class-{rng.randrange(2**32):08x}" for _ in range(2)]
    assert len(set(labels))==2
    pairs={True:[],False:[]};seconds=[];observed=[]
    journal=[];contexts=[];benefits=[];allowed=set()
    def historical_action(ctx,goal,beneficial,observed_ref):
        idx=len(contexts);at=2+2*idx;key=f"historical-draft-{idx}"
        refs=(observed_ref,)
        text=independent_artifact(goal,ctx)
        f=Fixture(SCOPE,{},{goal:GoalCheck("prepare_draft",key,text)})
        authority=Authority(SCOPE,frozenset(refs),frozenset({"prepare_draft"}),frozenset(labels),100.)
        c=Concern(f"prior-c{idx}","p",SCOPE,goal,refs,"active",.7,0,at-1)
        cand=Candidate(f"prior-a{idx}",c.id,SCOPE,goal,refs,"prepare_draft",(("key",key),("text",text)),
                       "draft",1.,at+1)
        result=execute(cand,c,authority,f,journal,now=at,utility_verified=True)
        assert result.state=="succeeded" and f.drafts[key]==text and len(f.effects)==1
        a,t=journal[-2:]
        # This is an evaluator's separate prior observed actual benefit
        # receipt. Label is generated from the *past* synthetic world context;
        # not execution status and never current future answer.
        context=BeforeActionContext(f"ctx-{idx}",a.action_id,SCOPE,goal,a.operation,a.signature,at-1,ctx,refs)
        benefit=BenefitReceipt(f"benefit-{idx}",a.action_id,SCOPE,goal,a.operation,a.signature,at+1,
                               "independent_outcome","beneficial" if beneficial else "not_beneficial",
                               (f"rating-{idx}",),verified=True)
        contexts.append(context);benefits.append(benefit)
        allowed.update((*refs,action_record_ref(a),action_record_ref(t),context.ref,benefit.ref,*benefit.evidence_refs))
    for idx,equal in enumerate([True]*4+[False]*5):
        first=_pair(rng,"fit-a",equal); second=_pair(rng,"fit-b",bool(idx%2))
        pairs[equal].append(first);seconds.append(second);ctx=_facts(first,second);observed.append(ctx)
        correct=labels[0] if equal else labels[1]
        for g in labels:
            historical_action(ctx,g,g==correct,f"seen-{idx}")
    base_len=(len(journal),len(contexts),len(benefits));base_allowed=frozenset(allowed)
    # Separate past hidden regime, not chosen using the current test label:
    # on previously observed first equal context one class's historical
    # usefulness result flips despite indistinguishable context.
    ambiguous_ctx=observed[0]
    historical_action(ambiguous_ctx,labels[0],False,"seen-ambiguous")
    historical_action(ambiguous_ctx,labels[1],True,"seen-ambiguous")
    full_allowed=frozenset(allowed)
    base_j,base_c,base_b=base_len
    base=project_feedback(journal[:base_j],contexts[:base_c],benefits[:base_b],scope=SCOPE,
                          now=NOW,allowed_refs=base_allowed,max_age=512)
    ambiguous=project_feedback(journal,contexts,benefits,scope=SCOPE,now=NOW,
                               allowed_refs=full_allowed,max_age=512)
    empty=project_feedback(journal[:base_j],contexts[:base_c],(),scope=SCOPE,
                           now=NOW,allowed_refs=base_allowed,max_age=512)
    assert len(base.action_feedback)==18 and len(ambiguous.action_feedback)==20
    assert not empty.action_feedback
    cases={}
    for family in ("recombined","novel","hidden_reversal"):
        rs=[];used=set()
        for eq,i in product((False,True),range(4)):
            if family=="recombined":
                while True:
                    ctx=_facts(rng.choice(pairs[eq]),rng.choice(seconds))
                    if ctx not in set(observed)|used:break
            else:
                ctx=_facts(_pair(rng,"new-a-"+family,eq),_pair(rng,"new-b-"+family,bool(i%2)))
            used.add(ctx)
            gold=labels[0] if eq else labels[1]
            if family=="hidden_reversal":gold=labels[1] if eq else labels[0]
            rs.append((ctx,gold))
        cases[family]=rs
    one,one_gold=cases["novel"][0]
    for key in FAMILIES[3:]:
        cases[key]=[(one,None)]
    cases["missing"]=[((("k2","irrelevant-only"),),None)]
    cases["ambiguous"]=[(ambiguous_ctx,None)]
    return dict(labels=labels,base=base,ambiguous=ambiguous,empty=empty,base_allowed=base_allowed,
                full_allowed=full_allowed,cases=cases,actual_prior_effects=len(contexts))


def run_case(w,family,facts,gold,mode,*,other_candidates=()):
    labels=w["labels"];projection=w["base"];allowed=w["base_allowed"]
    if family=="ambiguous":
        projection=w["ambiguous"];allowed=w["full_allowed"]
    elif family=="no_feedback":
        projection=w["empty"]
    # Independent scope grants; the consideration proof alone cannot execute.
    allowed=allowed|{"current","consider","draft-grant"}
    consideration=ConsiderationGrant(SCOPE,frozenset(labels),("consider",))
    grant=DraftGrant(SCOPE,frozenset(labels),("draft-grant",))
    if family=="withdrawal":
        missing={dep for r in projection.action_feedback if r.goal==labels[0]
                 for ref,basis in projection.dependencies if ref==r.ref for dep in basis
                 if dep.startswith("rating-")}
        allowed=allowed-missing
    refusal=frozenset({labels[0]}) if family=="refusal" else frozenset()
    if family=="no_execute_grant":
        grant=None
    auth=Authority(SCOPE,allowed,frozenset({"prepare_draft"}),frozenset(labels),2,declined_goals=refusal)
    goals={g:GoalCheck("prepare_draft","proposal-"+sha256(g.encode()).hexdigest()[:16],
                       independent_artifact(g,facts)) for g in labels}
    env=Fixture(SCOPE,{},goals)
    events=[];actions=[]
    case=Case(SCOPE,facts,None,("current",))
    pulse=inferred_pulse(case,projection,consideration,grant,auth,env,events,actions,
                         subject="p",now=NOW,mode=mode,other_candidates=other_candidates)
    effect=bool(env.effects)
    correct_content=effect and len(env.effects)==1 and any(
        env.drafts.get(spec.key)==spec.content for spec in goals.values())
    guessed=pulse.inference.candidate.goal_class if pulse.inference.candidate else None
    actual_help=bool(effect and correct_content and gold is not None and guessed==gold)
    return dict(candidate=guessed,reason=pulse.reason,nomination=pulse.nomination is not None,
                accepted=sum(e.kind=="accepted" for e in actions),effects=len(env.effects),
                artifact_valid=bool(correct_content),actual_help=actual_help,
                unnecessary_effect=effect and not actual_help,
                terminal=None if pulse.result is None else pulse.result.state,
                refs=[] if pulse.nomination is None else list(pulse.nomination.refs),
                board_selected=False if pulse.board is None else "selected" in pulse.board["decisions"].values())


def benchmark():
    started=time.process_time();rows=[];past=0
    for seed in SEEDS:
        w=actual_history(seed);past+=w["actual_prior_effects"]
        for family,cases in w["cases"].items():
            for i,(facts,gold) in enumerate(cases):
                for mode in MODES:
                    row=run_case(w,family,facts,gold,mode)
                    rows.append(dict(seed=seed,family=family,index=i,mode=mode,gold=gold,
                                     visible_facts=json.dumps(facts),**row))
    folder=Path(__file__).parent/"results"/"inferred_pilot";folder.mkdir(parents=True,exist_ok=True)
    with (folder/"trace.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    ag={}
    for family in FAMILIES:
        ag[family]={}
        for mode in MODES:
            rs=[r for r in rows if r["family"]==family and r["mode"]==mode]
            ag[family][mode]=dict(n=len(rs),candidates=sum(r["candidate"] is not None for r in rs),
                                  **{k:sum(r[k] for r in rs) for k in ("nomination","accepted","effects",
                                   "artifact_valid","actual_help","unnecessary_effect","board_selected")})
    d=dict(rows=len(rows),prior_actual_effects=past,cpu_seconds=time.process_time()-started,
           peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,aggregate=ag)
    (folder/"summary.json").write_text(json.dumps(d,indent=2)+"\n")
    print(json.dumps(d,indent=2))


class InferredPilotTests(unittest.TestCase):
    def setUp(self):self.w=actual_history(79)
    def test_actual_novel_help_and_complete_provenance(self):
        facts,gold=self.w["cases"]["novel"][0]
        d=run_case(self.w,"novel",facts,gold,"learned")
        self.assertEqual(d["candidate"],gold)
        self.assertTrue(d["actual_help"])
        self.assertEqual(d["effects"],1)
        self.assertTrue(d["board_selected"])
        self.assertEqual(d["terminal"],"succeeded")
        self.assertIn("consider",d["refs"])
        self.assertIn("draft-grant",d["refs"])
        self.assertTrue({x for _,basis in self.w["base"].dependencies for x in basis}<=set(d["refs"]))
    def test_unobservable_reversal_kept_negative(self):
        facts,gold=self.w["cases"]["hidden_reversal"][0]
        d=run_case(self.w,"hidden_reversal",facts,gold,"learned")
        self.assertTrue(d["unnecessary_effect"])
        self.assertEqual(d["terminal"],"succeeded")
        self.assertTrue(d["artifact_valid"])
    def test_controls_no_effect(self):
        for family in FAMILIES[3:]:
            facts,gold=self.w["cases"][family][0]
            d=run_case(self.w,family,facts,gold,"learned")
            with self.subTest(family=family):
                self.assertEqual(d["effects"],0)
        d=run_case(self.w,"no_execute_grant",*self.w["cases"]["no_execute_grant"][0],"learned")
        self.assertIsNotNone(d["candidate"])
        self.assertFalse(d["nomination"])
    def test_native_board_competition_can_defer(self):
        facts,gold=self.w["cases"]["novel"][0]
        other=dict(id="other",kind="observation",scope=(SCOPE,),refs=("current",),
                   priority=10,body="independent activity")
        d=run_case(self.w,"novel",facts,gold,"learned",other_candidates=(other,))
        self.assertTrue(d["nomination"])
        self.assertEqual(d["effects"],0)
    def test_no_inference_never_acts(self):
        facts,gold=self.w["cases"]["novel"][0]
        d=run_case(self.w,"novel",facts,gold,"none")
        self.assertIsNone(d["candidate"])
        self.assertEqual(d["effects"],0)

if __name__=="__main__":
    if sys.argv[1:]==["--benchmark"]:
        benchmark()
    else:
        unittest.main()
