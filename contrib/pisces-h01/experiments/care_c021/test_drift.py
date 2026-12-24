"""Drift evaluator, distinct module from learner. Run --benchmark for raw DEV."""
from collections import Counter
from dataclasses import replace
import csv
import json
from pathlib import Path
import random
import resource
import sys
import time
import unittest

from .contracts import Case, Episode
from .drift import Lifecycle, Receipt, replay
from .utility import Feedback, assess, train_feedback

SEEDS = (17, 19, 23, 29, 31)
SCENARIOS = ("stable", "reversal", "noisy", "reversal_without_feedback")
MODES = ("frozen", "all_history", "rolling", "lifecycle")


def _fixture(rng, prefix, i, equal, outcome):
    token = f"{prefix}-{i}-{rng.randrange(2**48):012x}"
    facts = (("k0",token),("k1",token if equal else token+"-different"))
    ep = Episode(f"{prefix}-{i}", "s", facts, "g", outcome)
    return Receipt(i, ep)


def _balanced(rng, n):
    out = []
    for _ in range(n//2):
        pair = [False, True]
        rng.shuffle(pair)
        out.extend(pair)
    return out


def scenario(seed, kind):
    rng = random.Random(seed)
    seed_rows = tuple(_fixture(rng, "seed", i, equal, equal)
                      for i,equal in enumerate(_balanced(rng,16)))
    stream = []
    for k,equal in enumerate(_balanced(rng,40)):
        changed = kind.startswith("reversal") and k>=8
        truth = not equal if changed else equal
        observed = truth
        if kind == "noisy" and k in {5,16,17,30}:
            observed = not truth
        if kind == "reversal_without_feedback" and changed:
            observed = None
        stream.append((_fixture(rng, "stream",16+k,equal,observed),truth))
    return seed_rows, tuple(stream)


def _case(r):
    e = r.episode
    return Case(e.scope,e.facts,e.goal,(e.ref,))


def benchmark(outdir):
    start = time.process_time()
    rows = []
    metrics = []
    for seed in SEEDS:
        for kind in SCENARIOS:
            initial, stream = scenario(seed,kind)
            learners = {m:Lifecycle("s","g",initial,mode=m) for m in MODES}
            groups = {m:[] for m in MODES}
            for k,(settled,truth) in enumerate(stream):
                # No settled labels in any Case. First all policies predict,
                # *then* evaluator passes observed outcome receipts.
                case = _case(settled)
                pending = {m:(agent.predict(case),agent.phase,agent.epoch)
                           for m,agent in learners.items()}
                for m,agent in learners.items():
                    pred,phase,epoch = pending[m]
                    agent.observe(settled)
                    asserted = pred.status in {"obstacle","clear"}
                    correct = asserted and (pred.status=="obstacle")==truth
                    row = dict(seed=seed,scenario=kind,mode=m,step=k,
                               scope=case.scope,goal=case.goal,ref=settled.episode.ref,
                               facts=json.dumps(case.facts),prediction=pred.status,
                               prediction_reason=pred.reason,score=pred.score,
                               prediction_refs=json.dumps(pred.refs),truth=truth,
                               observed=settled.episode.outcome,asserted=asserted,
                               correct=correct,phase_before=phase,epoch_before=epoch,
                               phase_after=agent.phase,epoch_after=agent.epoch)
                    rows.append(row)
                    groups[m].append(row)
            for m,group in groups.items():
                def counts(slice_):
                    asserted=sum(r["asserted"] for r in slice_)
                    correct=sum(r["correct"] for r in slice_)
                    return dict(n=len(slice_),asserted=asserted,correct=correct,wrong=asserted-correct,
                                abstain=len(slice_)-asserted)
                agent=learners[m]
                suspicion = [a-16 for a,_,to,_ in agent.transitions if to=="SUSPECT"]
                suspension = [a-16 for a,_,to,_ in agent.transitions if to=="SUSPENDED"]
                restoration = [a-16 for a,_,to,why in agent.transitions if to=="ACTIVE"]
                first_observed_contradiction = next((r["step"] for r in group if
                    r["asserted"] and r["observed"] is not None and
                    (r["prediction"]=="obstacle")!=r["observed"]),None)
                first_correct_new = next((r["step"] for r in group if r["epoch_before"]>0 and r["correct"]),None)
                metrics.append(dict(seed=seed,scenario=kind,mode=m,
                                    overall=counts(group),pre_change=counts(group[:8]),
                                    post_change=counts(group[8:]),suspect_steps=suspicion,
                                    suspend_steps=suspension,active_steps=restoration,
                                    observed_contradiction_step=first_observed_contradiction,
                                    detection_delay_from_observation=(suspicion[0]-first_observed_contradiction if suspicion and first_observed_contradiction is not None else None),
                                    recovery_step=first_correct_new,transitions=agent.transitions))
    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/"trace.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result=dict(cpu_seconds=time.process_time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cases=len(rows),metrics=metrics,aggregate={})
    for kind in SCENARIOS:
        result["aggregate"][kind]={}
        for mode in MODES:
            vals=[x for x in metrics if x["scenario"]==kind and x["mode"]==mode]
            result["aggregate"][kind][mode]={
                key:sum(v["overall"][key] for v in vals) for key in ("n","asserted","correct","wrong","abstain")
            }|{"suspicions":sum(len(v["suspect_steps"]) for v in vals),
               "suspensions":sum(len(v["suspend_steps"]) for v in vals),
               "recoveries":sum(v["recovery_step"] is not None for v in vals),
               "recovery_delay": [v["recovery_step"]-8 if v["recovery_step"] is not None else None for v in vals]}
    (outdir/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"cpu_seconds":result["cpu_seconds"],"peak_rss_kib":result["peak_rss_kib"],
                      "cases":result["cases"],"aggregate":result["aggregate"]},indent=2))


def recovery_extension(outdir):
    start=time.process_time()
    traces=[]
    summaries=[]
    for seed in SEEDS:
        initial,stream=scenario(seed,"noisy")
        rng=random.Random(seed+1000)
        tail=tuple((_fixture(rng,"tail",56+i,equal,equal),equal)
                   for i,equal in enumerate(_balanced(rng,40)))
        learners={m:Lifecycle("s","g",initial,mode=m) for m in MODES}
        for r,_ in stream:
            for agent in learners.values():
                agent.predict(_case(r))
                agent.observe(r)
        local={m:[] for m in MODES}
        for t,(receipt,truth) in enumerate(tail):
            case=_case(receipt)
            pending={m:(agent.predict(case),agent.phase,agent.epoch) for m,agent in learners.items()}
            for m,agent in learners.items():
                pred,phase,epoch=pending[m]
                asserted=pred.status in {"clear","obstacle"}
                correct=asserted and (pred.status=="obstacle")==truth
                agent.observe(receipt)
                row=dict(seed=seed,mode=m,step=40+t,ref=receipt.episode.ref,
                         facts=json.dumps(case.facts),prediction=pred.status,reason=pred.reason,
                         score=pred.score,refs=json.dumps(pred.refs),truth=truth,asserted=asserted,
                         correct=correct,phase_before=phase,epoch_before=epoch,
                         phase_after=agent.phase,epoch_after=agent.epoch)
                local[m].append(row);traces.append(row)
        for m,rows in local.items():
            asserted=sum(r["asserted"] for r in rows);correct=sum(r["correct"] for r in rows)
            first=next((r["step"] for r in rows if r["correct"]),None)
            recovered=next((r["step"] for r in rows if r["correct"] and r["epoch_before"]>0),None)
            summaries.append(dict(seed=seed,mode=m,n=len(rows),asserted=asserted,correct=correct,
                                  wrong=asserted-correct,abstain=len(rows)-asserted,first_correct=first,
                                  recovery_after_last_noise=None if recovered is None else recovered-30,
                                  transitions=learners[m].transitions))
    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/"recovery_extension.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(traces[0]))
        writer.writeheader();writer.writerows(traces)
    totals={m:{k:sum(x[k] for x in summaries if x["mode"]==m)
                 for k in ("n","asserted","correct","wrong","abstain")} for m in MODES}
    result=dict(cpu_seconds=time.process_time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cases=len(traces),aggregate=totals,per_seed=summaries)
    (outdir/"recovery_extension.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


class DriftTests(unittest.TestCase):
    def test_hidden_change_no_receipt_never_detected(self):
        seed,stream=scenario(17,"reversal_without_feedback")
        a=Lifecycle("s","g",seed)
        for i,(receipt,truth) in enumerate(stream):
            before=a.predict(_case(receipt))
            self.assertEqual(before.status in ("clear","obstacle"),True)
            self.assertEqual((before.status=="obstacle")==truth,i<8)
            a.observe(receipt)
        self.assertEqual(a.phase,"ACTIVE")
        self.assertEqual(a.epoch,0)
        self.assertEqual(a.transitions,[])

    def test_real_reversal_suspends_then_validates_new_model(self):
        seed,stream=scenario(17,"reversal")
        a=Lifecycle("s","g",seed)
        wrong=0
        recovery=None
        for i,(r,truth) in enumerate(stream):
            f=a.predict(_case(r))
            if f.status in {"obstacle","clear"}:
                if (f.status=="obstacle") != truth:
                    wrong+=1
                elif a.epoch and recovery is None:
                    recovery=i
            a.observe(r)
        self.assertEqual(wrong,1)
        self.assertEqual(a.phase,"ACTIVE")
        self.assertEqual(a.epoch,1)
        self.assertIsNotNone(recovery)
        self.assertGreater(recovery,8)
        self.assertEqual([t[2] for t in a.transitions],["SUSPECT","SUSPENDED","ACTIVE"])

    def test_single_noise_recovers_old_epoch(self):
        seed,stream=scenario(17,"stable")
        a=Lifecycle("s","g",seed)
        bad=replace(stream[0][0], episode=replace(stream[0][0].episode,outcome=not stream[0][1]))
        a.observe(bad)
        self.assertEqual(a.phase,"SUSPECT")
        for r,_ in stream[1:3]:
            a.observe(r)
        self.assertEqual(a.phase,"ACTIVE")
        self.assertEqual(a.epoch,0)

    def test_duplicate_signature_and_unknown_no_manufactured_confirmation(self):
        seed,stream=scenario(17,"reversal")
        a=Lifecycle("s","g",seed)
        changed=stream[8][0]
        a.observe(changed)
        self.assertEqual(a.phase,"SUSPECT")
        self.assertFalse(a.observe(changed))
        duplicate=Receipt(changed.ordinal+1, replace(changed.episode,ref="another-ref"))
        a.observe(duplicate)
        self.assertEqual(a.phase,"SUSPECT")
        unknown=Receipt(changed.ordinal+2,replace(stream[10][0].episode,outcome=None))
        a.observe(unknown)
        self.assertEqual(a.phase,"SUSPECT")
        self.assertEqual(len(a.suspect_comparisons),1)

    def test_scope_goal_and_out_of_order_receipt(self):
        seed,stream=scenario(17,"stable")
        a=Lifecycle("s","g",seed)
        r=stream[0][0]
        self.assertFalse(a.observe(replace(r,episode=replace(r.episode,scope="foreign"))))
        self.assertFalse(a.observe(replace(r,episode=replace(r.episode,goal="foreign"))))
        self.assertEqual(a.predict(replace(_case(r),scope="foreign")).status,"unknown")
        a.observe(r)
        with self.assertRaises(ValueError):
            a.observe(replace(r,episode=replace(r.episode,outcome=not r.episode.outcome)))
        with self.assertRaises(ValueError):
            a.observe(replace(stream[1][0],ordinal=r.ordinal))

    def test_replay_revocation_and_refusal_survives_relearning(self):
        seed,stream=scenario(17,"reversal")
        rows=tuple(r for r,_ in stream)
        a=replay("s","g",seed,rows)
        self.assertEqual(a.epoch,1)
        future=replace(_case(rows[-1]),evidence_refs=("new-current",))
        f=a.predict(future)
        # Choose current observation that gives obstacle after reversal.
        future=replace(future,facts=(("k0","xx"),("k1","yy")))
        f=a.predict(future)
        self.assertEqual(f.status,"obstacle")
        ref=a.active_refs[0]
        allowed={r.episode.ref for r in (*seed,*rows)}-{ref}
        b=replay("s","g",seed,rows,allowed_refs=allowed)
        c=replay("s","g",tuple(r for r in seed if r.episode.ref!=ref),tuple(r for r in rows if r.episode.ref!=ref))
        self.assertEqual(b.predict(future),c.predict(future))
        self.assertNotIn(ref,b.predict(future).refs)
        model=train_feedback((Feedback("declined","s","g",future.facts,None,True),))
        result=assess(future,f,model,allowed_refs=frozenset((*f.refs,"declined")))
        self.assertEqual(result.reason,"explicit_goal_refusal")
        self.assertEqual(result.action,"wait")


if __name__=="__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark(Path(__file__).parent/"results"/"drift_c024")
    elif sys.argv[1:] == ["--extension"]:
        recovery_extension(Path(__file__).parent/"results"/"drift_c024")
    else:
        unittest.main()
