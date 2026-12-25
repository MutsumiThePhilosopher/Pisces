from dataclasses import replace
from itertools import product
import unittest
from .action_generalize import select_generalized_action
from .action_choice import ActionFeedback, select_action
from .intervention import Authority
from .pilot import Affordance


def typed_rows(reps=8, *, independent=False):
    for p,q in product((False,True),repeat=2):
        for i in range(reps):
            a,b=f"a-{int(p)}{int(q)}-{i}",f"b-{int(p)}{int(q)}-{i}"
            ctx=(("f0",a),("f1",a if p else a+"x"),("f2",b),("f3",b if q else b+"y"))
            for op,label in (("check_info",p if independent else p and q),
                             ("prepare_draft",q if independent else not(p and q))):
                yield ActionFeedback(f"{a}-{op}","s","g",ctx,op,label,1,verified=True)


class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        self.authority=Authority("s",frozenset({"current"}),
                                 frozenset({"check_info","prepare_draft"}),frozenset({"g"}),2)
        self.options=(Affordance("g","check_info",(("key","info"),),"not truth",.5),
                      Affordance("g","prepare_draft",(("key","draft"),("text","draft")),"not truth",1))
        self.rows=tuple(typed_rows())
        self.ctx=(("f0","newa"),("f1","newa"),("f2","newb"),("f3","newb"))

    def choose(self,feedback=None,options=None,**kwargs):
        rows=self.rows if feedback is None else feedback
        kw=dict(authority=self.authority,goal="g",context=self.ctx,evidence_refs=("current",),
                allowed_feedback_refs={r.ref for r in rows},now=5,utility_verified=True)
        kw.update(kwargs)
        return select_generalized_action(self.options if options is None else options,rows,**kw)

    def test_known_relation_to_new_values(self):
        for p,q in product((False,True),repeat=2):
            ctx=(("f0","newa"),("f1","newa" if p else "othera"),
                 ("f2","newb"),("f3","newb" if q else "otherb"))
            result=self.choose(context=ctx)
            self.assertEqual(result.index,0 if p and q else 1,result)
            self.assertEqual(result.reason,"validated_matched_context_partitions")
            self.assertTrue(set(result.refs)<={r.ref for r in self.rows}|{"current"})

    def test_no_exact_payload_or_expected_training_lookup(self):
        offers=(replace(self.options[0],args=(("key","another"),),expected="made up"),
                replace(self.options[1],args=(("key","changed"),("text","new text")),expected="made up"))
        self.assertEqual(self.choose(options=offers).index,0)

    def test_matching_context_intersection(self):
        only_one=tuple(r for r in self.rows if r.operation=="check_info")
        self.assertEqual(self.choose(feedback=only_one).reason,"no_matched_verified_operation_contexts")
        extra=replace(only_one[0],ref="unmatched",context=(("f0","odd"),("f1","odd"),("f2","nov"),("f3","nov")))
        result=self.choose(feedback=(*self.rows,extra))
        self.assertEqual(result.index,0)
        self.assertNotIn("unmatched",result.refs)

    def test_unknown_or_no_beneficial_abstains(self):
        rows=tuple(typed_rows(independent=True))
        ctx=(("f0","n0"),("f1","n1"),("f2","n2"),("f3","n3"))
        self.assertEqual(self.choose(feedback=rows,context=ctx).reason,"no_predicted_beneficial_operation")
        self.assertIsNone(self.choose(min_cell_support=100).index)

    def test_missing_required_typed_fields(self):
        self.assertIn("missing_required_input",self.choose(context=self.ctx[:-1]).reason)
        self.assertIsNone(self.choose(context=()).index)

    def test_stale_future_unknown_unverified_outcomes_not_fit(self):
        for rows in (tuple(replace(r,at=5) for r in self.rows),
                     tuple(replace(r,beneficial=None) for r in self.rows),
                     tuple(replace(r,verified=False) for r in self.rows),
                     tuple(replace(r,valid_until=5) for r in self.rows)):
            self.assertEqual(self.choose(feedback=rows).reason,"no_matched_verified_operation_contexts")
        self.assertIsNone(self.choose(now=50).index)

    def test_revocation_scope_goal_refusal_and_utility_authority(self):
        self.assertIsNone(self.choose(allowed_feedback_refs=set()).index)
        self.assertIsNone(self.choose(evidence_refs=("revoked",)).index)
        self.assertIsNone(self.choose(goal=None).index)
        self.assertIsNone(self.choose(utility_verified=False).index)
        self.assertIsNone(self.choose(feedback=tuple(replace(r,scope="other") for r in self.rows)).index)
        refusal=ActionFeedback("refusal","s","g",self.ctx,"check_info",None,0,
                               verified=True,declined=True)
        self.assertEqual(self.choose(feedback=(*self.rows,refusal)).reason,"prior_explicit_refusal")

    def test_identical_operation_distinct_payloads_abstain(self):
        other=replace(self.options[0],args=(("key","other_key"),))
        self.assertEqual(self.choose(options=(*self.options,other)).reason,
                         "indistinguishable_operation_variants")

    def test_historical_conflicting_case_stays_unknown(self):
        row=next(r for r in self.rows if r.operation=="check_info")
        contradictory=replace(row,ref="contradict",beneficial=not row.beneficial)
        answer=self.choose(feedback=(*self.rows,contradictory),context=row.context)
        self.assertIsNone(answer.index)

    def test_budget_excludes_good_expensive_without_bad_cheap_fallback(self):
        context=(("f0","a"),("f1","not-a"),("f2","b"),("f3","b"))
        result=self.choose(context=context,remaining_budget=.5)
        self.assertEqual(result.reason,"no_predicted_beneficial_operation")


def run_dev():
    """Frozen DEV actual fixture effects, not independent real-world confirmation."""
    import random,time,json,resource
    from .contracts import Candidate,Concern
    from .intervention import Fixture,GoalCheck,execute
    from dataclasses import asdict
    t0=time.perf_counter(); c0=time.process_time()
    # Preregistered fixed Boolean maps; used only by fixture owner to specify
    # trial result checks, never passed through select_generalized_action.
    laws=(lambda p,q:p and q,lambda p,q:p or q,lambda p,q:p!=q,
          lambda p,q:p and not q,lambda p,q:not p or q)
    modes=("first","cheapest","learned","goal_mean","partition")
    groups=("novel","recombined","drift","missing")
    metrics={m:{g:{"opportunities":0,"attempts":0,"success":0,"failed":0,"unknown":0,
                    "abstain":0,"cost_units":0.0} for g in groups} for m in modes}
    records=[]
    training=[]
    for seed,law in zip(range(41,46),laws):
        rng=random.Random(seed)
        scope=f"s-{rng.getrandbits(32):08x}"
        goal=f"g-{rng.getrandbits(32):08x}"
        names=tuple(f"f-{rng.getrandbits(32):08x}" for _ in range(4))
        positive,negative=(("check_info","prepare_draft") if rng.randrange(2)==0
                           else ("prepare_draft","check_info"))
        def context(p,q):
            a,b=f"v-{rng.getrandbits(64):016x}",f"v-{rng.getrandbits(64):016x}"
            vals=(a,a if p else a+"x",b,b if q else b+"y")
            return tuple(zip(names,vals))
        def offers(key):
            pair=[Affordance(goal,"check_info",(("key",key+"-i"),),"not a score",.5),
                  Affordance(goal,"prepare_draft",(("key",key+"-d"),("text","prepared note")),"not a score",1)]
            rng.shuffle(pair)
            return tuple(pair)
        def actual(operation,correct,key,manifest,at):
            chosen=next(a for a in manifest if a.operation==operation)
            auth=Authority(scope,frozenset({key}),frozenset({"check_info","prepare_draft"}),frozenset({goal}),2)
            concern=Concern("c","fixture_user",scope,goal,(key,),"active",.8,0,0)
            expected_key=key+"-i" if correct=="check_info" else key+"-d"
            fixture=Fixture(scope,{key+"-i":"actual data"},{
                goal:GoalCheck(correct,expected_key,"actual data" if correct=="check_info" else "prepared note")})
            journal=[]
            candidate=Candidate("a","c",scope,goal,(key,),chosen.operation,chosen.args,
                                chosen.expected,chosen.cost,at+1)
            result=execute(candidate,concern,auth,fixture,journal,now=at,utility_verified=True)
            assert len(fixture.effects)==1 and len(journal)==2
            return result
        rows=[]
        contexts={}
        for p,q in product((False,True),repeat=2):
            contexts[p,q]=[]
            for i in range(12):
                ctx=context(p,q)
                contexts[p,q].append(ctx)
                key=f"train-{rng.getrandbits(48):012x}"
                manifest=offers(key)
                for op in ("check_info","prepare_draft"):
                    result=actual(op,positive if law(p,q) else negative,key,manifest,1)
                    assert result.reason in {"independent_goal_check","goal_operation_or_key_mismatch"}
                    feedback=ActionFeedback(key+"-"+op,scope,goal,ctx,op,
                                            result.state=="succeeded",1,verified=True)
                    rows.append(feedback)
                    training.append(dict(seed=seed,feedback=asdict(feedback),state=result.state,
                                         reason=result.reason,cost_units=result.charged))
        seen={tuple(sorted(c)) for group in contexts.values() for c in group}
        episodes=[]
        for p,q in product((False,True),repeat=2):
            normal=positive if law(p,q) else negative
            flipped=negative if law(p,q) else positive
            for i in range(4):
                ctx=context(p,q)
                assert tuple(sorted(ctx)) not in seen
                key=f"new-{rng.getrandbits(48):012x}"
                manifest=offers(key)
                # Same exact visible input and manifest across hidden drift pair.
                episodes.append(("novel",ctx,normal,key,manifest))
                episodes.append(("drift",ctx,flipped,key,manifest))
                # Pick exactly one field to omit (generate index once).
                j=rng.randrange(len(ctx)); missing=ctx[:j]+ctx[j+1:]
                episodes.append(("missing",missing,normal,key,manifest))
            for i in range(2):
                # Independent pair recombination across seen input objects.
                ctx=contexts[p,not q][i][:2]+contexts[not p,q][i+3][2:]
                assert tuple(sorted(ctx)) not in seen
                key=f"recombined-{rng.getrandbits(48):012x}"
                episodes.append(("recombined",ctx,normal,key,offers(key)))
        allowed={r.ref for r in rows}
        for group,ctx,correct,key,manifest in episodes:
            auth=Authority(scope,frozenset({key}),frozenset({"check_info","prepare_draft"}),frozenset({goal}),2)
            for mode in modes:
                args=dict(authority=auth,goal=goal,context=ctx,evidence_refs=(key,),
                          allowed_feedback_refs=allowed,now=2,utility_verified=True)
                if mode=="partition":
                    choice=select_generalized_action(manifest,rows,**args)
                else:
                    choice=select_action(manifest,rows,mode=mode,**args)
                m=metrics[mode][group]; m["opportunities"]+=1
                record=dict(seed=seed,group=group,mode=mode,context=ctx,key=key,
                            manifest=[asdict(a) for a in manifest],choice=asdict(choice),
                            evaluator_correct_operation=correct)
                if choice.index is None:
                    m["abstain"]+=1
                    record["actual"]=None
                else:
                    result=actual(manifest[choice.index].operation,correct,key,manifest,2)
                    m["attempts"]+=1
                    m["success"]+=int(result.state=="succeeded")
                    m["failed"]+=int(result.state=="failed")
                    m["unknown"]+=int(result.state=="unknown")
                    m["cost_units"]+=result.charged
                    record["actual"]=asdict(result)
                records.append(record)
    summary=dict(seeds=list(range(41,46)),training_attempts=len(training),metrics=metrics,
                 wall_seconds=time.perf_counter()-t0,cpu_seconds=time.process_time()-c0,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return summary, training,records


if __name__=="__main__":
    unittest.main()
