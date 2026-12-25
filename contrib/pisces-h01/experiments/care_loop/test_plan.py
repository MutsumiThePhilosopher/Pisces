from dataclasses import asdict,replace
import json
import unittest
from .plan import (State,TransitionReceipt,StandingGoal,PlanAuthority,Tool,PlanFixture,
                   StepEvent,plan_next,execute_step,remaining_plan_resources,satisfies)


def state(s)->State:
    return (("field",s),)


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.s,self.a,self.b,self.g,self.t,self.u=map(state,"sabgtu")
        self.graph={(self.s,"trap"):self.t,(self.t,"back"):self.s,
                    (self.s,"first"):self.a,(self.a,"second"):self.g,
                    (self.s,"alt"):self.b,(self.b,"finish"):self.g,
                    (self.s,"direct"):self.g}
        self.tools=tuple(Tool(k,c) for k,c in (("trap",.2),("back",.2),("first",.8),
                    ("second",.8),("alt",1.),("finish",1.),("direct",2.5)))
        self.rows=tuple(TransitionReceipt(f"{op}-{i}","scope",before,op,after,1,True)
                        for (before,op),after in self.graph.items() for i in range(2))
        self.goal=StandingGoal("standing","scope",self.g,("standing-ref",))
        self.authority=PlanAuthority("scope",frozenset({"state-ref","standing-ref"}|{r.ref for r in self.rows}),
                                     frozenset(t.id for t in self.tools),frozenset({"standing"}),4.)
        self.fixture=PlanFixture("scope",self.s,self.graph)
        self.log=[]
    def choose(self,current=None,goal=None,tools=None,rows=None,authority=None,**kw):
        args=dict(current_refs=("state-ref",),now=2,utility_verified=True)
        args.update(kw)
        return plan_next(current or self.s,goal or self.goal,tools if tools is not None else self.tools,
                         self.rows if rows is None else rows,authority or self.authority,**args)
    def execute(self,choice,step_id="step1",current=None,fixture=None,log=None,authority=None,rows=None,**kw):
        args=dict(current_refs=("state-ref",),now=2,utility_verified=True)
        args.update(kw)
        return execute_step(step_id,choice,current or self.s,self.goal,self.tools,
                            self.rows if rows is None else rows,authority or self.authority,
                            fixture or self.fixture,self.log if log is None else log,**args)

    def test_shortest_cost_not_cheapest_edge_or_direct(self):
        path=self.choose()
        self.assertEqual((path.path,path.cost,path.next_cost),(("first","second"),1.6,.8))
        self.assertEqual(self.choose(mode="greedy").operation,"trap")
        self.assertEqual(self.choose(mode="one_step").operation,"direct")
        self.assertTrue(set(path.refs)<=self.authority.refs)

    def test_no_current_request_standing_goal_and_two_actual_steps(self):
        step=self.execute(self.choose())
        self.assertEqual((step.state,step.actual_after),("succeeded",self.a))
        auth=replace(self.authority,refs=self.authority.refs|{step.receipt.ref})
        rows=(*self.rows,step.receipt)
        budget,blocked,unknown=remaining_plan_resources(self.log,auth,self.goal)
        self.assertFalse(unknown)
        choice=self.choose(current=self.a,authority=auth,rows=rows,now=3,
                           remaining_budget=budget,blocked_edges=blocked)
        second=self.execute(choice,step_id="step2",current=self.a,authority=auth,rows=rows,now=3)
        self.assertEqual((second.state,self.fixture.read_visible()),("succeeded",self.g))
        self.assertEqual(len(self.fixture.effects),2)
        self.assertAlmostEqual(sum(e.cost for e in self.log),1.6)

    def test_unreachable_and_no_goal_permission(self):
        self.assertEqual(self.choose(goal=replace(self.goal,desired=self.u)).status,"wait")
        self.assertEqual(self.choose(authority=replace(self.authority,goals=frozenset())).status,"wait")
        self.assertEqual(self.choose(utility_verified=False).status,"wait")

    def test_revoked_operation_after_choice_never_executes(self):
        original=self.choose()
        auth=replace(self.authority,operations=self.authority.operations-{"first"})
        self.assertEqual(self.execute(original,authority=auth).state,"denied")
        self.assertEqual(self.log,[])
        self.assertEqual(self.fixture.effects,[])
        self.assertEqual(self.choose(authority=auth).path,("alt","finish"))

    def test_malformed_or_incomplete_evidence_waits(self):
        self.assertEqual(self.choose(current_refs=("withdrawn",)).status,"wait")
        self.assertEqual(self.choose(goal=replace(self.goal,refs=())).status,"wait")
        self.assertEqual(self.choose(goal=replace(self.goal,expires_at=2)).status,"wait")
        self.assertEqual(self.choose(authority=replace(self.authority,declined_goals={"standing"})).status,"wait")

    def test_unknown_sparse_duplicate_stale_prior_no_supported_path(self):
        only=tuple(r for r in self.rows if r.ref.endswith("-0"))
        self.assertEqual(self.choose(rows=(*only,*only)).status,"wait")
        self.assertEqual(self.choose(rows=tuple(replace(r,after=None) for r in self.rows)).status,"wait")
        self.assertEqual(self.choose(now=40).status,"wait")
        self.assertEqual(self.choose(rows=tuple(replace(r,at=2) for r in self.rows)).status,"wait")

    def test_conflicting_receipt_disables_only_edge(self):
        contradiction=TransitionReceipt("contradiction","scope",self.s,"first",self.t,1,True)
        auth=replace(self.authority,refs=self.authority.refs|{contradiction.ref})
        self.assertEqual(self.choose(rows=(*self.rows,contradiction),authority=auth).path,("alt","finish"))
        # Even a new schema outcome must be contradictory evidence, not ignored.
        changed=replace(contradiction,after=(("other_field","value"),))
        self.assertEqual(self.choose(rows=(*self.rows,changed),authority=auth).path,("alt","finish"))

    def test_hidden_drift_actual_readback_then_safe_replan(self):
        fixture=PlanFixture("scope",self.s,{**self.graph,(self.s,"first"):self.t})
        result=self.execute(self.choose(),fixture=fixture)
        self.assertEqual((result.state,result.actual_after),("mismatch",self.t))
        auth=replace(self.authority,refs=self.authority.refs|{result.receipt.ref})
        rows=(*self.rows,result.receipt)
        budget,blocked,unresolved=remaining_plan_resources(self.log,auth,self.goal)
        self.assertFalse(unresolved)
        choice=self.choose(current=self.t,authority=auth,rows=rows,now=3,
                           remaining_budget=budget,blocked_edges=blocked)
        self.assertEqual(choice.path,("back","alt","finish"))
        self.assertEqual(self.execute(choice,step_id="step2",current=self.t,authority=auth,
                                      rows=rows,fixture=fixture,now=3).state,"succeeded")

    def test_unknown_effect_quarantine_and_no_repeat(self):
        fixture=PlanFixture("scope",self.s,self.graph,faults={"step1":"after"})
        choice=self.choose()
        r=self.execute(choice,fixture=fixture)
        self.assertEqual((r.state,r.receipt),("unknown",None))
        self.assertEqual(len(fixture.effects),1)
        self.assertEqual(self.execute(choice,fixture=fixture).state,"unknown")
        self.assertEqual(self.execute(choice,step_id="new-id",fixture=fixture).reason,"unresolved_goal_quarantine")
        self.assertEqual(len(fixture.effects),1)

    def test_accepted_only_crash_restart_does_not_repeat_effect(self):
        fixture=PlanFixture("scope",self.s,self.graph,faults={"step1":"crash"})
        choice=self.choose()
        with self.assertRaises(KeyboardInterrupt):
            self.execute(choice,fixture=fixture)
        self.assertEqual(len(self.log),1)
        rows=json.loads(json.dumps([asdict(e) for e in self.log]))
        rebuilt=[StepEvent(**{**e,"before":tuple(tuple(p) for p in e["before"]),
                                  "expected_after":tuple(tuple(p) for p in e["expected_after"]),
                                  "refs":tuple(e["refs"])}) for e in rows]
        fresh=PlanFixture("scope",self.s,self.graph)
        self.assertEqual(self.execute(choice,fixture=fresh,log=rebuilt).state,"unknown")
        self.assertEqual(self.execute(choice,step_id="fresh-id",fixture=fresh,log=rebuilt).state,"denied")
        self.assertFalse(fresh.effects)

    def test_untrusted_status_not_verified_effect(self):
        fixture=PlanFixture("scope",self.s,self.graph,faults={"step1":"bad_return"})
        self.assertEqual(self.execute(self.choose(),fixture=fixture).state,"succeeded")
        changed=PlanFixture("scope",self.a,self.graph)
        self.assertEqual(self.execute(self.choose(),fixture=changed,log=[]).reason,"actual_current_state_changed")

    def test_current_state_before_execution_recheck(self):
        f=PlanFixture("scope",self.b,self.graph)
        self.assertEqual(self.execute(self.choose(),fixture=f).reason,"actual_current_state_changed")
        self.assertFalse(f.effects)

    def test_budget_plan_no_path_if_cannot_complete(self):
        self.assertEqual(self.choose(remaining_budget=1.).status,"wait")
        self.assertEqual(self.choose(mode="greedy",remaining_budget=1.).operation,"trap")

    def test_exact_state_required_and_fresh_goal_already_satisfied(self):
        self.assertEqual(self.choose(current=state("new")).status,"wait")
        self.assertEqual(self.choose(current=self.g).status,"satisfied")


def run_dev():
    """Frozen fresh-seed protocol, actual isolated fixture effects."""
    import random,time,resource
    t0=time.perf_counter();c0=time.process_time()
    groups=("stable","revoked","unreachable","drift","stale")
    modes=("plan","greedy","one_step")
    metrics={mode:{group:dict(worlds=0,goals_reached=0,attempted_steps=0,matched_steps=0,
                              mismatch_steps=0,failed_steps=0,unknown_steps=0,denied_steps=0,
                              waits=0,cost_units=0.) for group in groups} for mode in modes}
    training=[];cases=[]
    for seed in range(701,706):
        rng=random.Random(seed)
        scope=f"s-{rng.getrandbits(40):010x}"
        goal_id=f"g-{rng.getrandbits(40):010x}"
        field=f"field-{rng.getrandbits(40):010x}"
        states={role:((field,f"v-{rng.getrandbits(40):010x}"),) for role in "SABGTU"}
        operations={role:f"op-{rng.getrandbits(40):010x}" for role in
                    ("trap","back","first","second","alt","finish","direct")}
        s,a,b,g,t,u=(states[x] for x in "SABGTU")
        graph={(s,operations["trap"]):t,(t,operations["back"]):s,
               (s,operations["first"]):a,(a,operations["second"]):g,
               (s,operations["alt"]):b,(b,operations["finish"]):g,
               (s,operations["direct"]):g}
        tools=tuple(Tool(operations[role],c) for role,c in
                    (("trap",.2),("back",.2),("first",.8),("second",.8),("alt",1.),
                     ("finish",1.),("direct",2.5)))
        past=[]
        for (before,op),target in graph.items():
            for rep in range(2):
                ref=f"train-{rng.getrandbits(48):012x}"
                fixture=PlanFixture(scope,before,graph)
                visible_before=fixture.read_visible()
                fixture._apply(ref,op)
                actual=fixture._readback(ref)
                row=TransitionReceipt(ref,scope,visible_before,op,actual,1,True)
                assert len(fixture.effects)==1 and actual==target
                past.append(row)
                training.append(dict(seed=seed,receipt=asdict(row),effect=asdict(fixture.effects[0])))
        for group in groups:
            for mode in modes:
                wanted=u if group=="unreachable" else g
                goal=StandingGoal(goal_id,scope,wanted,("standing-ref",))
                operations_allowed=frozenset(x.id for x in tools)
                if group=="revoked":
                    operations_allowed-= {operations["first"]}
                auth=PlanAuthority(scope,frozenset({"state-ref","standing-ref"}|{r.ref for r in past}),
                    operations_allowed,frozenset({goal_id}),4.)
                actual_graph={**graph,(s,operations["first"]):t} if group=="drift" else graph
                fixture=PlanFixture(scope,s,actual_graph)
                events=[];history=list(past);trace=[];current_refs=("state-ref",)
                now=50 if group=="stale" else 2
                m=metrics[mode][group];m["worlds"]+=1
                for turn in range(6):
                    if satisfies(fixture.read_visible(),goal.desired):
                        break
                    budget,blocked,unresolved=remaining_plan_resources(events,auth,goal)
                    if unresolved:
                        break
                    current=fixture.read_visible()
                    choice=plan_next(current,goal,tools,history,auth,current_refs=current_refs,now=now,
                                     utility_verified=True,remaining_budget=budget,mode=mode,
                                     blocked_edges=blocked)
                    step=dict(turn=turn,visible_before=current,choice=asdict(choice),result=None)
                    if choice.status!="select":
                        m["waits"]+=int(choice.status=="wait")
                        trace.append(step);break
                    result=execute_step(f"step-{turn}",choice,current,goal,tools,history,auth,
                                        fixture,events,current_refs=current_refs,now=now,
                                        utility_verified=True,mode=mode)
                    step["result"]=asdict(result);trace.append(step)
                    if result.state in ("denied","wait"):
                        m["denied_steps"]+=int(result.state=="denied")
                        m["waits"]+=int(result.state=="wait")
                        break
                    m["attempted_steps"]+=1
                    count_key={"succeeded":"matched_steps","mismatch":"mismatch_steps",
                               "failed":"failed_steps","unknown":"unknown_steps"}[result.state]
                    m[count_key]+=1
                    m["cost_units"]+=result.charged
                    if result.receipt is not None:
                        history.append(result.receipt)
                        auth=replace(auth,refs=auth.refs|{result.receipt.ref})
                        current_refs=(result.receipt.ref,)
                    if result.state in ("unknown","failed"):
                        break
                    # Match or mismatch: next pulse reads actual state, updated
                    # admitted observed transition, and recomputes single step.
                    now+=1
                final=fixture.read_visible()
                reached=satisfies(final,goal.desired)
                m["goals_reached"]+=int(reached)
                cases.append(dict(seed=seed,group=group,mode=mode,standing_goal=asdict(goal),
                    starting_state=s,tools=[asdict(x) for x in tools],allowed_ops=sorted(operations_allowed),
                    initial_receipt_refs=[r.ref for r in past],trace=trace,action_events=[asdict(e) for e in events],
                    actual_effects=[asdict(e) for e in fixture.effects],final_state=final,
                    independently_goal_reached=reached))
    summary=dict(seeds=list(range(701,706)),training_attempts=len(training),metrics=metrics,
                 wall_seconds=time.perf_counter()-t0,cpu_seconds=time.process_time()-c0,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return summary,training,cases
