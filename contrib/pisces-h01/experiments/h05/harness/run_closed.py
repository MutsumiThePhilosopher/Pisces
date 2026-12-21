"""Actual learned-baseline closed evaluation. Prespecified cases; no filtering.
Run from any directory: python run_closed.py --results result_dir
"""
from __future__ import annotations
import argparse, json, sys, time, platform, resource
from pathlib import Path
import numpy as np
from harness import ResearchSession, filehash
from codec import unpack

BASE=Path(__file__).resolve().parents[1]/"baselines"
TRAIN_SEEDS=(11,23,47)
FAMILIES=("delay","relation","dynamic","twohop")
BASE_TEST_SEED=987_130

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--results",type=Path,default=Path(__file__).with_name("results"));parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--max-cases",type=int,default=12,help="use preset cases in order; default all")
    args=parser.parse_args();args.results.mkdir(parents=True,exist_ok=True);base=args.base.resolve()
    sys.path.insert(0,str(base))
    import data
    import torch
    torch.set_num_threads(1)
    summary={"protocol":"preseal worker before independent world/event generation; state only; query created after sealed restore ack",
             "planned_train_seeds":TRAIN_SEEDS,"planned_families":FAMILIES,"planned_cases":len(TRAIN_SEEDS)*len(FAMILIES),
             "test_seed_base":BASE_TEST_SEED,"length":24,"extra_ticks":2,"elapsed":2,
             "state_cap_bytes":1024,"claim":"N09 scoped isolation & equivalence; tiny task scores exploratory only",
             "python":sys.version,"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),
             "harness_source_hashes":{p.name:filehash(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
             "generator_sha256":filehash(base/'data.py'),"core_sha256":filehash(base/'core.py'),"schema_sha256":filehash(base/'schema.py'),
             "status":"RUNNING","cases":[]}
    (args.results/'manifest.json').write_text(json.dumps(summary,indent=2))
    started=time.perf_counter()
    for index,(seed,family) in enumerate((s,f) for s in TRAIN_SEEDS for f in FAMILIES):
        if index>=args.max_cases:break
        # Numeric core and seed of frozen slow weights are pinned before creating fresh test world.
        model=base/'results'/f'gru-s{seed}.npz';r={"case_index":index,"train_seed":seed,"family":family,"history_seed":BASE_TEST_SEED+index*1009,"query_seed":BASE_TEST_SEED+31+index*1031}
        session=ResearchSession(core_path=base/'core.py',model_path=model,mode='N-closed',scope='synthetic_world',max_state_bytes=1024).initialize()
        try:
            session.prepare_closed(ticks=2,elapsed=2)
            history_started=time.time_ns()
            h,truth=data.history(r["history_seed"],"test",family,24)
            with torch.no_grad():
                for x in h.events:session.observe(x)
            snapshot=session.checkpoint(); history_ended=time.time_ns(); holder={}
            def prospective_question():
                selected=data.score_query(h,truth,r["query_seed"])
                holder["query"]=selected.query.copy();holder["label"]=selected.expected
                return selected.query
            report=session.closed_readout(prospective_question,ticks=2,elapsed=2)
            # Evaluator computes a matched local numeric output only after query was genuinely generated.
            arrays,_,_=unpack(snapshot,model_sha256=session.model_sha256,profile_sha256=session.profile_sha256,scope=session.scope,max_bytes=session.max_state_bytes)
            with torch.no_grad():
                target_state=session.core.restore(arrays)
                target_state=session.core.advance(target_state,2,2)
                parent_logits=np.asarray(session.core.readout(target_state,holder["query"])).reshape(-1)
            actual=np.array(report['result']['logits'],dtype=np.float32)
            readset=report['result']['reads'];net=report['result']['network_events']
            forbidden_read_events=[x for x in readset if x['phase'] in ('sealed_restore','sealed_query')]
            forbidden_net_events=[x for x in net if x['phase']!='sealed_probe']
            checks={"seal_before_history":report['sealed']['sealed_wall_ns']<=history_started,
                    "history_before_question":history_ended<=report['query_started_wall_ns'],
                    "question_after_restore":report['query_after_seal'],"no_unexpected_sealed_file_attempt":not forbidden_read_events,
                    "no_unexpected_network_attempt":not forbidden_net_events,"logits_equal":bool(np.allclose(parent_logits,actual,rtol=1e-6,atol=1e-7)),
                    "bounded_state":report['sealed']['state_bytes']<=1024 and report['result']['state_bytes_after']<=1024}
            r.update(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,expected=int(holder['label']),predicted=int(actual.argmax()),correct=bool(actual.argmax()==holder['label']),parent_logits=parent_logits.tolist(),
                     wall_s=report['wall_ns']/1e9,readout_s=report['result']['readout_ns']/1e9,peak_rss_kib=report['peak_rss_kib'],state_bytes=report['sealed']['state_bytes'],
                     snapshot_hash=snapshot['sha256'],checkpoint_wire_bytes=len(json.dumps(snapshot,separators=(",",":"),sort_keys=True).encode()),profile_sha256=session.profile_sha256,model_sha256=session.model_sha256,history_started_wall_ns=history_started,history_ended_wall_ns=history_ended,
                     python_read_event_count=len(readset),network_event_count=len(net),source=h.source,world=h.world)
            (args.results/f'raw-{index:02d}.json').write_text(json.dumps(report,indent=2))
        except Exception as exc:
            r.update(status='FAIL',error_type=type(exc).__name__,error=str(exc))
        finally:
            if session.channel is not None:session.channel.close();session.channel=None
        summary['cases'].append(r); print(index,seed,family,r['status'],r.get('predicted'),r.get('expected'),r.get('state_bytes'),flush=True)
        (args.results/'manifest.json').write_text(json.dumps(summary,indent=2))
    passed=sum(x['status']=='PASS' for x in summary['cases']); n=len(summary['cases']);resolved=[x for x in summary['cases'] if 'correct' in x]
    summary.update(status='PASS' if passed==n==summary['planned_cases'] else 'PARTIAL' if passed else 'FAIL',boundary_cases_passed=passed,boundary_cases_total=n,
                   correct=sum(x['correct'] for x in resolved),scored=len(resolved),wall_s=time.perf_counter()-started,parent_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   limitations=["trusted fixed bootstrap and reviewed model code, not an adversarial arbitrary-native-code sandbox", "Python audit read events; kernel deny-default after seal, ptrace whole-process syscall audit unavailable", "structured 41D synthetic input and four-class local output; PS-08 long natural speech/code NOT_RUN", "all cases retained; accuracy does not follow from boundary pass"])
    (args.results/'manifest.json').write_text(json.dumps(summary,indent=2));print(f"boundary {passed}/{n}; accuracy {summary['correct']}/{summary['scored']}")
    return 0 if summary['status']=='PASS' else 1

if __name__=='__main__':raise SystemExit(main())
