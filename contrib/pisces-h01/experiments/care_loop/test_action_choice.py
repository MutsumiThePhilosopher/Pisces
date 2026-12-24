from dataclasses import replace
import unittest
from .action_choice import ActionFeedback, normalize_context, select_action
from .intervention import Authority
from .pilot import Affordance


class ActionChoiceTests(unittest.TestCase):
    def setUp(self):
        self.scope="fixture"
        self.goal="goal"
        self.ctx=(("phase","pending"),("format","raw"))
        self.refs=frozenset({"now1","now2"})
        self.auth=Authority(self.scope,self.refs,frozenset({"check_info","prepare_draft","ask_user"}),
                            frozenset({self.goal}),4.0)
        self.cheap=Affordance(self.goal,"check_info",(("key","thing"),),"untrusted",.5)
        self.draft=Affordance(self.goal,"prepare_draft",(("key","other"),("text","draft")),"untrusted",1.0)
        self.options=(self.cheap,self.draft)
        self.feedback=tuple(
            ActionFeedback(f"{op}-{i}",self.scope,self.goal,self.ctx,op,value,i,verified=True)
            for op,value in (("check_info",False),("prepare_draft",True))
            for i in range(1,4)
        )

    def choose(self,options=None,feedback=None,**kw):
        opts=self.options if options is None else options
        rows=self.feedback if feedback is None else feedback
        args=dict(authority=self.auth,goal=self.goal,context=self.ctx,evidence_refs=self.refs,
                  allowed_feedback_refs=frozenset(r.ref for r in rows),now=5,utility_verified=True)
        args.update(kw)
        return select_action(opts,rows,**args)

    def test_bad_cheap_vs_verified_good_expensive(self):
        self.assertEqual(self.choose(mode="first").index,0)
        self.assertEqual(self.choose(mode="cheapest").index,0)
        got=self.choose()
        self.assertEqual((got.status,got.index,got.reason),("select",1,"verified_context_operation"))
        self.assertAlmostEqual(got.score,.6)
        self.assertEqual(set(got.refs),self.refs|{f"prepare_draft-{i}" for i in range(1,4)})

    def test_order_invariant_operation_choice(self):
        self.assertEqual(self.choose(options=(self.draft,self.cheap)).index,0)

    def test_only_operation_and_visible_context_not_content_or_report(self):
        other=(replace(self.cheap,expected="definitely useful"),
               replace(self.draft,args=(("key","different"),("text","new text")),expected="failure"))
        self.assertEqual(self.choose(options=other).index,1)

    def test_sparse_unknown_and_unverified_are_not_negative_or_support(self):
        positives=[r for r in self.feedback if r.operation=="prepare_draft"]
        extra=(replace(positives[2],beneficial=None),replace(positives[2],ref="unverified",verified=False))
        self.assertEqual(self.choose(feedback=(*positives[:2],*extra)).index,None)
        rows=(*positives,replace(positives[2],ref="unknown",beneficial=None),
              replace(positives[2],ref="unverified_bad",beneficial=False,verified=False))
        self.assertEqual(self.choose(feedback=rows).index,1)

    def test_conflicting_verified_outcomes_abstain(self):
        rows=tuple(replace(r,beneficial=(i%2==0)) for i,r in enumerate(self.feedback)
                   if r.operation=="prepare_draft")
        self.assertIsNone(self.choose(feedback=rows).index)

    def test_ref_duplicates_do_not_create_support(self):
        one=next(r for r in self.feedback if r.operation=="prepare_draft")
        self.assertIsNone(self.choose(feedback=(one,one,one)).index)
        collision=self.choose(feedback=(one,replace(one,beneficial=False)))
        self.assertEqual(collision.reason,"conflicting_feedback_ref")

    def test_future_current_and_stale_feedback_not_used(self):
        rows=tuple(replace(r,at=5) for r in self.feedback)
        self.assertIsNone(self.choose(feedback=rows).index)
        self.assertIsNone(self.choose(now=40,max_age=30).index)
        rows=tuple(replace(r,valid_until=5) for r in self.feedback)
        self.assertIsNone(self.choose(feedback=rows).index)

    def test_unknown_context_abstains_goal_mean_ablation_transfers(self):
        ctx=(("phase","complete"),("format","raw"))
        self.assertIsNone(self.choose(context=ctx).index)
        self.assertEqual(self.choose(context=ctx,mode="goal_mean").index,1)

    def test_normalization_field_order_not_semantics(self):
        self.assertEqual(normalize_context(self.ctx),normalize_context(tuple(reversed(self.ctx))))
        self.assertEqual(self.choose(context=tuple(reversed(self.ctx))).index,1)
        self.assertIsNone(self.choose(context=(("phase","Pending"),("format","raw"))).index)
        self.assertEqual(self.choose(context=(("phase","one"),("phase","two"))).reason,
                         "invalid_evidence_or_context")

    def test_same_goal_distinct_observable_context_opposite_choice(self):
        ctx2=(("phase","complete"),("format","raw"))
        other=tuple(replace(r,ref="other-"+r.ref,context=ctx2,beneficial=not r.beneficial)
                    for r in self.feedback)
        rows=(*self.feedback,*other)
        self.assertEqual(self.choose(feedback=rows).index,1)
        self.assertEqual(self.choose(feedback=rows,context=ctx2).index,0)
        self.assertIsNone(self.choose(feedback=rows,mode="goal_mean").index)

    def test_scope_goal_isolation_and_revocation(self):
        changed=tuple(replace(r,scope="other") for r in self.feedback)
        self.assertIsNone(self.choose(feedback=changed).index)
        self.assertIsNone(self.choose(allowed_feedback_refs=set()).index)
        self.assertIsNone(self.choose(evidence_refs={"withdrawn"}).index)
        self.assertIsNone(self.choose(goal=None).index)

    def test_refusal_veto_all_modes_including_stale_and_different_context(self):
        refusal=ActionFeedback("no",self.scope,self.goal,(("phase","elsewhere"),),
                               "ask_user",None,0,verified=True,declined=True,valid_until=2)
        rows=(*self.feedback,refusal)
        for mode in ("first","cheapest","goal_mean","learned"):
            self.assertEqual(self.choose(feedback=rows,mode=mode).reason,"prior_explicit_refusal")
        self.assertIsNone(self.choose(authority=replace(self.auth,declined_goals={self.goal})).index)

    def test_authority_utility_budget_shared_gates(self):
        for mode in ("first","cheapest","goal_mean","learned"):
            self.assertIsNone(self.choose(mode=mode,utility_verified=False).index)
            self.assertIsNone(self.choose(mode=mode,remaining_budget=.1).index)
            self.assertIsNone(self.choose(mode=mode,authority=replace(self.auth,operations=set())).index)
        self.assertIsNone(self.choose(remaining_budget=.5).index) # cheap known-bad only
        self.assertEqual(self.choose(mode="cheapest",remaining_budget=.5).index,0)

    def test_operation_class_cannot_disambiguate_payload_variants(self):
        alt=replace(self.draft,args=(("key","alt"),("text","different")))
        choice=self.choose(options=(self.cheap,self.draft,alt))
        self.assertEqual(choice.reason,"indistinguishable_operation_variants")
        self.assertIsNone(choice.index)
        self.assertEqual(self.choose(options=(self.cheap,self.draft,self.draft)).index,1)

    def test_ask_quiet_channel_cap_and_cost(self):
        ask=Affordance(self.goal,"ask_user",(("key","query"),("question","When?"),
                                            ("channel","synthetic_inbox")),"text",.5)
        rows=tuple(ActionFeedback(f"ask-{i}",self.scope,self.goal,self.ctx,"ask_user",True,i,verified=True)
                   for i in range(1,4))
        self.assertIsNone(self.choose(options=(ask,),feedback=rows).index)
        auth=replace(self.auth,channels=frozenset({"synthetic_inbox"}),question_cap=2)
        self.assertEqual(self.choose(options=(ask,),feedback=rows,authority=auth).index,0)
        self.assertIsNone(self.choose(options=(ask,),feedback=rows,authority=auth,remaining_questions=0).index)
        self.assertIsNone(self.choose(options=(ask,),feedback=rows,authority=replace(auth,quiet_until=6)).index)
        self.assertIsNone(self.choose(options=(replace(ask,cost=0),),feedback=rows,authority=auth).index)

    def test_unseen_operation_abstain_no_oracle_fallback(self):
        self.assertIsNone(self.choose(options=(self.cheap,),feedback=()).index)
        self.assertIsNone(self.choose(options=(self.cheap,),feedback=self.feedback).index)

    def test_cost_weight_and_zero_net_worth_abstain(self):
        self.assertIsNone(self.choose(cost_weight=1.0).index)


def synthetic_comparison():
    """Actual C04 fixture effects in arbitrary fresh keys.

    DEV mechanism smoke only: generated environments encode one of two
    operation-class benefits per observable context, not real human care.
    Training observes independent result checks; held-out candidate generator
    has no access to the fixture goal evaluator or training outcome labels.
    """
    import random
    from .contracts import Candidate, Concern
    from .intervention import Fixture, GoalCheck, execute
    metrics={m:{"known_success":0,"known_attempts":0,"novel_success":0,
                "novel_attempts":0,"abstentions":0,"cost":0.0}
             for m in ("first","cheapest","goal_mean","learned")}
    trained=0
    for seed in range(5):
        rng=random.Random(seed)
        scope=f"scope-{seed}"
        goal=f"g-{rng.getrandbits(32):08x}"
        contexts=tuple((("context",f"ctx-{rng.getrandbits(32):08x}"),) for _ in range(3))
        correct_ops=list(("check_info","prepare_draft"))
        rng.shuffle(correct_ops)
        correct_ops.append(rng.choice(correct_ops))
        feedback=[]
        def evaluate(operation,correct,key,scope,goal,refs,at):
            offers=manifest(goal,key)
            chosen=next(a for a in offers if a.operation==operation)
            owner=Authority(scope,frozenset(refs),frozenset({"check_info","prepare_draft"}),frozenset({goal}),2.0)
            concern=Concern("concern", "fixture_user",scope,goal,tuple(sorted(refs)),"active",.7,0,0)
            expected_key=key+"-i" if correct=="check_info" else key+"-d"
            fixture=Fixture(scope,{key+"-i":"visible info"},
                            {goal:GoalCheck(correct,expected_key,
                                             "visible info" if correct=="check_info" else "prepared note")})
            journal=[]
            candidate=Candidate("act","concern",scope,goal,tuple(sorted(refs)),chosen.operation,
                                chosen.args,chosen.expected,chosen.cost,at+1)
            result=execute(candidate, concern, owner, fixture, journal,now=at,utility_verified=True)
            assert len(fixture.effects)==1 and len(journal)==2
            return result
        def manifest(goal,key):
            return (Affordance(goal,"check_info",(("key",key+"-i"),),"not a score",.5),
                    Affordance(goal,"prepare_draft",(("key",key+"-d"),("text","prepared note")),"not a score",1.0))
        for ci in range(2):
            for operation in ("check_info","prepare_draft"):
                for rep in range(3):
                    key=f"train-{rng.getrandbits(48):012x}"
                    at=1+len(feedback)
                    result=evaluate(operation,correct_ops[ci],key,scope,goal,{key},at)
                    # Independent mismatch is an observed negative. Unknown
                    # or generic transport failure would remain missing.
                    assert result.reason in {"independent_goal_check","goal_operation_or_key_mismatch"}
                    feedback.append(ActionFeedback(key,scope,goal,contexts[ci],operation,
                                                   result.state=="succeeded",at,verified=True))
                    trained+=1
        for ci in range(3):
            key=f"holdout-{rng.getrandbits(48):012x}"
            refs={key}
            options=list(manifest(goal,key))
            rng.shuffle(options)
            auth=Authority(scope,frozenset(refs),frozenset({"check_info","prepare_draft"}),frozenset({goal}),2.0)
            # Policy receives identical visible candidate data and past receipts.
            for mode,counts in metrics.items():
                got=select_action(tuple(options),tuple(feedback),authority=auth,goal=goal,
                    context=contexts[ci],evidence_refs=refs,
                    allowed_feedback_refs={r.ref for r in feedback},now=20,
                    utility_verified=True,mode=mode)
                group="known" if ci<2 else "novel"
                if got.index is None:
                    counts["abstentions"]+=1
                    continue
                op=options[got.index].operation
                result=evaluate(op,correct_ops[ci],key,scope,goal,refs,20)
                counts[group+"_attempts"]+=1
                counts[group+"_success"]+=(result.state=="succeeded")
                counts["cost"]+=result.charged
    return {"independently_checked_training_attempts":trained,
            "known_worlds":10,"novel_worlds":5,"metrics":metrics}


class ActualFixtureComparison(unittest.TestCase):
    def test_actual_prior_effects_and_new_alternatives(self):
        result=synthetic_comparison()
        self.assertEqual(result["independently_checked_training_attempts"],60)
        known=result["metrics"]
        self.assertEqual((known["learned"]["known_attempts"],known["learned"]["known_success"]),(10,10))
        self.assertEqual(known["learned"]["novel_attempts"],0)
        self.assertEqual(known["cheapest"]["known_success"],5)
        self.assertLess(known["first"]["known_success"],known["learned"]["known_success"])
        self.assertEqual(known["goal_mean"]["known_attempts"],0)
