"""Fresh DEV, no evaluator imported into the lifecycle implementation."""
from dataclasses import replace
import csv
import json
from pathlib import Path
import random
import resource
import sys
import time
import unittest

from .drift import Lifecycle, Receipt
from .drift_revalidation import RevalidationLifecycle,replay_revalidated
from .test_drift import _balanced,_fixture,_case

SEEDS=(37,41,43,47,53)
SCENARIOS=("stable","reversal","noisy","intermittent","no_feedback")
MODES=("frozen","all_history","rolling","lifecycle","revalidated")


def scenario(seed,kind):
    rng=random.Random(seed)
    initial=tuple(_fixture(rng,"seed",i,equal,equal)
                  for i,equal in enumerate(_balanced(rng,16)))
    events=[]
    for k,equal in enumerate(_balanced(rng,64)):
        flip=(kind in {"reversal","no_feedback"} and k>=8) or (
            kind=="intermittent" and (8<=k<20 or 36<=k<52))
        truth=equal != flip
        observed=truth
        if kind=="noisy" and k in {5,16,17,30}:
            observed=not truth
        if kind=="no_feedback" and k>=8:
            observed=None
        events.append((_fixture(rng,"stream",16+k,equal,observed),truth))
    return initial,tuple(events)


def benchmark(outdir):
    start=time.process_time()
    rows=[]
    metrics=[]
    for seed in SEEDS:
        for kind in SCENARIOS:
            initial,stream=scenario(seed,kind)
            policies={m:Lifecycle("s","g",initial,mode=m) for m in MODES[:-1]}
            policies["revalidated"]=RevalidationLifecycle("s","g",initial)
            local={m:[] for m in MODES}
            for step,(receipt,truth) in enumerate(stream):
                case=_case(receipt)
                pending={m:(a.predict(case),a.phase,a.epoch) for m,a in policies.items()}
                for m,a in policies.items():
                    finding,phase,epoch=pending[m]
                    asserted=finding.status in {"clear","obstacle"}
                    correct=asserted and (finding.status=="obstacle")==truth
                    a.observe(receipt)
                    row=dict(seed=seed,scenario=kind,mode=m,step=step,ref=receipt.episode.ref,
                             facts=json.dumps(case.facts),status=finding.status,reason=finding.reason,
                             score=finding.score,refs=json.dumps(finding.refs),asserted=asserted,
                             correct=correct,truth=truth,observed=receipt.episode.outcome,
                             phase_before=phase,phase_after=a.phase,
                             epoch_before=epoch,epoch_after=a.epoch)
                    rows.append(row)
                    local[m].append(row)
            for m,a in policies.items():
                rr=local[m]
                asserted=sum(x["asserted"] for x in rr);correct=sum(x["correct"] for x in rr)
                old=[i-16 for i,_,state,why in a.transitions
                     if state=="ACTIVE" and why=="old_epoch_prequential_revalidated"]
                new=[i-16 for i,_,state,why in a.transitions
                     if state=="ACTIVE" and why=="fresh_epoch_prequential_validated"]
                susp=[i-16 for i,_,state,why in a.transitions if state=="SUSPENDED"]
                suspect=[i-16 for i,_,state,why in a.transitions if state=="SUSPECT"]
                active=[i-16 for i,_,state,why in a.transitions if state=="ACTIVE"]
                metrics.append(dict(seed=seed,scenario=kind,mode=m,n=len(rr),asserted=asserted,
                                    correct=correct,wrong=asserted-correct,abstain=len(rr)-asserted,
                                    coverage=asserted/len(rr),accuracy=correct/asserted if asserted else None,
                                    old_restore_steps=old,new_epoch_steps=new,suspension_steps=susp,
                                    suspect_steps=suspect,active_steps=active,transitions=a.transitions))
    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/"trace.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary={}
    for kind in SCENARIOS:
        summary[kind]={}
        for m in MODES:
            xs=[x for x in metrics if x["scenario"]==kind and x["mode"]==m]
            totals={k:sum(x[k] for x in xs) for k in ("n","correct","wrong","abstain","asserted")}
            totals.update(old_restorations=sum(len(x["old_restore_steps"]) for x in xs),
                          new_epochs=sum(len(x["new_epoch_steps"]) for x in xs),
                          suspensions=sum(len(x["suspension_steps"]) for x in xs),
                          suspicions=sum(len(x["suspect_steps"]) for x in xs),
                          first_recovery_steps=[x["active_steps"][0] if x["active_steps"] else None for x in xs])
            summary[kind][m]=totals
    result=dict(cpu_seconds=time.process_time()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cases=len(rows),metrics=metrics,aggregate=summary)
    (outdir/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"cpu_seconds":result["cpu_seconds"],"peak_rss_kib":result["peak_rss_kib"],
                      "cases":len(rows),"aggregate":summary},indent=2))


def burst_fixture():
    initial,stream=scenario(37,"stable")
    burst=[]
    for r,truth in stream[:2]:
        burst.append(replace(r,episode=replace(r.episode,outcome=not truth)))
    return initial,tuple(burst),tuple(r for r,_ in stream[2:])


class RevalidationTests(unittest.TestCase):
    def test_burst_noise_restores_original_only_after_six_new_balanced_receipts(self):
        initial,burst,clean=burst_fixture()
        a=RevalidationLifecycle("s","g",initial)
        old_model=a.model
        for r in burst:
            a.observe(r)
        self.assertEqual(a.phase,"SUSPENDED")
        for r in clean[:5]:
            self.assertEqual(a.predict(_case(r)).status,"unknown")
            a.observe(r)
        self.assertEqual(a.phase,"SUSPENDED")
        a.observe(clean[5])
        self.assertEqual(a.phase,"ACTIVE")
        self.assertEqual(a.model,old_model)
        self.assertEqual(a.epoch,0)
        self.assertEqual(a.transitions[-1][-1],"old_epoch_prequential_revalidated")
        self.assertTrue({r.episode.ref for r in clean[:6]} <= set(a.predict(_case(clean[6])).refs))

    def test_genuine_reversal_does_not_restore_obsolete_model(self):
        initial,stream=scenario(37,"reversal")
        a=RevalidationLifecycle("s","g",initial)
        old=a.model
        for r,truth in stream:
            a.predict(_case(r))
            a.observe(r)
        self.assertEqual(a.phase,"ACTIVE")
        self.assertNotEqual(a.model,old)
        self.assertEqual(a.epoch,1)
        self.assertFalse(any(x[-1]=="old_epoch_prequential_revalidated" for x in a.transitions))
        self.assertTrue(any(x[-1]=="fresh_epoch_prequential_validated" for x in a.transitions))

    def test_wrong_old_validation_resets_streak_and_unknown_no_vote(self):
        initial,burst,clean=burst_fixture()
        a=RevalidationLifecycle("s","g",initial)
        for r in (*burst,*clean[:4]):
            a.observe(r)
        self.assertEqual(len(a.old_streak),4)
        unknown=replace(clean[4],episode=replace(clean[4].episode,outcome=None))
        a.observe(unknown)
        self.assertEqual(len(a.old_streak),4)
        conflict=replace(clean[5],episode=replace(clean[5].episode,outcome=not clean[5].episode.outcome))
        a.observe(conflict)
        self.assertFalse(a.old_streak)
        self.assertEqual(a.phase,"SUSPENDED")

    def test_repeat_prior_config_cannot_restore_model(self):
        initial,burst,clean=burst_fixture()
        a=RevalidationLifecycle("s","g",initial)
        for r in burst:
            a.observe(r)
        for i,r in enumerate(initial[:8]):
            a.observe(Receipt(18+i,replace(r.episode,ref="copy-"+r.episode.ref)))
        self.assertFalse(a.old_streak)
        self.assertEqual(a.phase,"SUSPENDED")

    def test_withdrawal_replays_old_proof(self):
        initial,burst,clean=burst_fixture()
        stream=(*burst,*clean[:6])
        got=replay_revalidated("s","g",initial,stream)
        self.assertEqual(got.phase,"ACTIVE")
        dropped=clean[5].episode.ref
        allow={r.episode.ref for r in (*initial,*stream)}-{dropped}
        revoked=replay_revalidated("s","g",initial,stream,allowed_refs=allow)
        self.assertEqual(revoked.phase,"SUSPENDED")
        self.assertNotIn(dropped,revoked.predict(_case(clean[6])).refs)
        self.assertEqual(revoked.predict(_case(clean[6])).status,"unknown")

if __name__=="__main__":
    if sys.argv[1:]==["--benchmark"]:
        benchmark(Path(__file__).parent/"results"/"drift_revalidation")
    else:
        unittest.main()
