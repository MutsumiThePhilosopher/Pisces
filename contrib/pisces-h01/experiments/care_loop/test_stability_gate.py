"""Actual C04 fixture effects after independent C02 stability gate."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import sys
import unittest

from ..care_cp0.contracts import Observation
from ..care_c021.contracts import Episode
from ..care_c021.drift import Receipt
from ..care_c021.drift_revalidation import replay_revalidated
from ..care_c021.utility import Feedback
from .compose import propose
from .contracts import ConcernEvent
from .intervention import Authority,Fixture,GoalCheck
from .pilot import pulse,Affordance
from .stability_gate import ActionFeedbackReceipt,PhaseProof,UsefulnessReceipt,guarded_pulse,stable_propose


SCOPE="synthetic"
GOAL="g0"
SUBJECT="p"
FACTS=(("a","current-x"),("b","current-y"))
PHASE="phase"


def world_rows(first,n,reverse=False):
    result=[]
    for i in range(first,first+n):
        val=f"value-{i}"
        equal=i%2==0
        facts=(("a",val),("b",val if equal else val+"x"))
        ep=Episode(f"world-{i}",SCOPE,facts,GOAL,equal if reverse else not equal)
        result.append(Receipt(i,ep))
    return tuple(result)


def bundle(stream=(), *, allowed=None, usefulness=True, feedback=(), at=100,case_ordinal=100):
    seed=world_rows(0,16)
    obs=(Observation("goal",SUBJECT,SCOPE,at,"goal",GOAL),
         Observation("now-a",SUBJECT,SCOPE,at,"a",FACTS[0][1]),
         Observation("now-b",SUBJECT,SCOPE,at,"b",FACTS[1][1]))
    utility=tuple(UsefulnessReceipt(80+i,Feedback(f"help-{i}",SCOPE,GOAL,FACTS,True))
                  for i in range(2)) if usefulness else ()
    refs=frozenset(("goal","now-a","now-b",PHASE,*(r.episode.ref for r in (*seed,*stream)),
                    *(r.feedback.ref for r in utility),*(r.ref for r in feedback)))
    if allowed is not None:
        refs=frozenset(allowed)
    state=replay_revalidated(SCOPE,GOAL,seed,stream,allowed_refs=refs)
    proof=PhaseProof(SCOPE,GOAL,state.phase,state.epoch,state.cursor,(PHASE,),
                     tuple(dict.fromkeys(r.episode.ref for r in (*seed,*stream) if r.episode.ref in refs)))
    return dict(events=obs,seed_receipts=seed,stream_receipts=tuple(stream),usefulness_receipts=utility,
                action_feedback=tuple(feedback),subject=SUBJECT,scope=SCOPE,now=100,goal_key="goal",
                case_ordinal=case_ordinal,phase_proof=proof,allowed_refs=refs,max_case_age=10)


def fixture():
    return Fixture(SCOPE,{},{GOAL:GoalCheck("prepare_draft","note","visible public text")})


def authority(refs,**k):
    return Authority(SCOPE,refs,frozenset({"prepare_draft"}),frozenset({GOAL}),2,**k)


def offers():
    return (Affordance(GOAL,"prepare_draft",(("key","note"),("text","visible public text")),
                      "draft",1.),)


def do_guarded(args, *, env=None, concerns=None, actions=None, auth=None):
    env=fixture() if env is None else env
    auth=authority(args["allowed_refs"]) if auth is None else auth
    kwargs={k:v for k,v in args.items() if k not in {"scope","allowed_refs"}}
    return guarded_pulse(**kwargs,affordances=offers(),authority=auth,fixture=env,
                         concern_events=[] if concerns is None else concerns,
                         action_events=[] if actions is None else actions)


class StabilityGateTests(unittest.TestCase):
    def test_actual_positive_fixture_and_phase_refs(self):
        args=bundle()
        env=fixture()
        view,board,result=do_guarded(args,env=env)
        self.assertEqual(result.state,"succeeded")
        self.assertEqual(len(env.effects),1)
        self.assertIn(PHASE,view.opportunity.refs)
        self.assertTrue(set(view.opportunity.refs)<=args["allowed_refs"])
        self.assertTrue(set(view.case.evidence_refs)<set(view.opportunity.refs))

    def test_first_observed_contradiction_blocks_existing_care(self):
        args=bundle()
        good=stable_propose(**args)
        self.assertIsNotNone(good.opportunity)
        env=fixture()
        # Existing active care can survive a host pulse. Guarded operation must
        # not consume this formerly positive proposal after a settled conflict.
        concerns=[ConcernEvent("prior-care",99,SCOPE,"observe",good.opportunity)]
        # observed_at is 100, so ensure native history chronology legal.
        concerns=[replace(concerns[0],at=100)]
        changed=world_rows(16,1,reverse=True)
        args=bundle(changed)
        self.assertEqual(args["phase_proof"].phase,"SUSPECT")
        view,board,result=do_guarded(args,env=env,concerns=concerns)
        self.assertEqual(view.decision.reason,"belief_suspect")
        self.assertIsNone(result)
        self.assertIsNone(board)
        self.assertFalse(env.effects)
        self.assertEqual(len(concerns),1)

    def test_phase_support_and_current_case_rechecked(self):
        args=bundle()
        old=args["phase_proof"]
        for proof in (replace(old,phase="SUSPENDED"),replace(old,through=old.through-1),
                      replace(old,refs=("unauthorized",)),replace(old,goal="other")):
            with self.subTest(proof=proof):
                out=stable_propose(**(args|{"phase_proof":proof}))
                self.assertIsNone(out.opportunity)
        out=stable_propose(**(args|{"allowed_refs":args["allowed_refs"]-{PHASE}}))
        self.assertEqual(out.decision.reason,"missing_or_stale_phase_proof")
        stale=bundle(at=70)
        self.assertEqual(stable_propose(**stale).decision.reason,"stale_or_missing_current_case")
        missing=args|{"allowed_refs":args["allowed_refs"]-{"now-a"}}
        self.assertIsNone(stable_propose(**missing).opportunity)

    def test_world_replay_withdrawn_proof_no_longer_current(self):
        args=bundle()
        # An unrelated old support withdrawal can leave phase and cursor
        # unchanged; the old basis proof still cannot be reused.
        allowed=args["allowed_refs"]-{"world-0"}
        reduced=stable_propose(**(args|{"allowed_refs":allowed}))
        self.assertEqual(reduced.decision.reason,"missing_or_stale_phase_proof")
        removed={r.episode.ref for r in args["seed_receipts"] if r.episode.outcome}
        args["allowed_refs"]=args["allowed_refs"]-removed
        self.assertIsNone(stable_propose(**args).opportunity)
        # Even a refreshed phase proof should reflect insufficient admitted fit,
        # never silently retain the revoked old model.
        state=replay_revalidated(SCOPE,GOAL,args["seed_receipts"],(),allowed_refs=args["allowed_refs"])
        args["phase_proof"]=PhaseProof(SCOPE,GOAL,state.phase,state.epoch,state.cursor,(PHASE,),
                                      tuple(r.episode.ref for r in args["seed_receipts"] if r.episode.ref in args["allowed_refs"]))
        self.assertIsNone(stable_propose(**args).opportunity)

    def test_chronology_and_future_world_feedback_fail_closed(self):
        args=bundle()
        r=world_rows(16,1,reverse=True)[0]
        args["allowed_refs"]=args["allowed_refs"]|{r.episode.ref}
        args["stream_receipts"]=(replace(r,ordinal=101),)
        self.assertEqual(stable_propose(**args).decision.reason,"invalid_authorized_stream")
        args=bundle()
        a,b=args["seed_receipts"][:2]
        args["seed_receipts"]=(b,a,*args["seed_receipts"][2:])
        self.assertEqual(stable_propose(**args).decision.reason,"invalid_authorized_stream")
        args=bundle()
        args["usefulness_receipts"]=(replace(args["usefulness_receipts"][0],ordinal=100),)
        self.assertEqual(stable_propose(**args).decision.reason,"invalid_authorized_stream")

    def test_action_success_never_usefulness_or_world_label(self):
        success=(ActionFeedbackReceipt(90,"action-success",SCOPE,GOAL,"succeeded"),)
        args=bundle(usefulness=False,feedback=success)
        out=stable_propose(**args)
        self.assertEqual(out.finding.status,"obstacle")
        self.assertIsNone(out.opportunity)
        self.assertEqual(out.decision.reason,"benefit_unobserved_or_sparse")
        # Distinct typed receipt cannot be passed on other channel.
        args["usefulness_receipts"]=success
        self.assertEqual(stable_propose(**args).decision.reason,"invalid_authorized_stream")
        decline=(ActionFeedbackReceipt(90,"action-decline",SCOPE,GOAL,"declined"),)
        args=bundle(feedback=decline)
        self.assertEqual(stable_propose(**args).decision.reason,"explicit_action_refusal")
        # Shared ref identity across channels also fails closed (even generator).
        args=bundle()
        args["action_feedback"]=iter((ActionFeedbackReceipt(90,"help-0",SCOPE,GOAL,"succeeded"),))
        self.assertEqual(stable_propose(**args).decision.reason,"ambiguous_receipt_role")

    def test_native_refusal_still_independent(self):
        args=bundle()
        env=fixture()
        view,_,result=do_guarded(args,env=env,auth=authority(args["allowed_refs"],declined_goals=frozenset({GOAL})))
        self.assertIsNotNone(view.opportunity)
        self.assertEqual(result.state,"denied")
        self.assertFalse(env.effects)


def compare(outdir):
    traces=[]
    # Host/evaluator uses independent sandboxed fixture per pulse to ensure
    # native action ID idempotency/resolved concern doesn't conceal opportunity
    # errors. Same observation, old initial world model, actual usefulness
    # receipts, action affordance, Authority and GoalCheck across two arms.
    # hidden truth: mismatch becomes clear after step 0. No receipt at step1.
    # First new contradictory settlement available before step2, all receipts
    # thereafter independent factual cases.
    for step,stream in enumerate(((),(),world_rows(16,1,reverse=True),
                                  world_rows(16,2,reverse=True),world_rows(16,16,reverse=True))):
        args=bundle(stream)
        truth=step==0
        for mode in ("static_partition","guarded"):
            env=fixture()
            auth=authority(args["allowed_refs"])
            if mode=="guarded":
                view,_,result=do_guarded(args,env=env,auth=auth)
            else:
                view=propose(args["events"],tuple(r.episode for r in args["seed_receipts"]),
                             tuple(r.feedback for r in args["usefulness_receipts"]),subject=SUBJECT,
                             scope=SCOPE,now=100,goal_key="goal",allowed_refs=args["allowed_refs"],
                             engine="partition")
                _,result=pulse(view.opportunity,offers(),[],[],auth,env,now=100)
            traces.append(dict(step=step,mode=mode,hidden_obstacle=truth,
                               world_feedback_count=len(stream),phase=args["phase_proof"].phase,
                               epoch=args["phase_proof"].epoch,desire=view.decision.action,
                               reason=view.decision.reason,prediction=view.finding.status,
                               result=None if result is None else result.state,effects=len(env.effects),
                               unnecessary_effect=bool(env.effects) and not truth,
                               refs=json.dumps(view.finding.refs)))
    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/"trace.csv").open("w",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(traces[0]));writer.writeheader();writer.writerows(traces)
    aggregate={m:{k:sum(r[k] for r in traces if r["mode"]==m) for k in ("effects","unnecessary_effect")}
               for m in ("static_partition","guarded")}
    result=dict(aggregate=aggregate,rows=traces)
    (outdir/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(aggregate))


if __name__=="__main__":
    if sys.argv[1:]==["--compare"]:
        compare(Path(__file__).parent/"results"/"stability_gate")
    else:
        unittest.main()
