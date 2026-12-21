"""Paired N-closed representative F02; both independent workers restored before shared question."""
from __future__ import annotations
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from harness import ResearchSession,filehash
from run_closed import ROOT,seed_for
from p01_data import sample_history,sample_queries,oracle,decode_event,VALUE

def run(args):
    if args.seed_stdin:
        if args.seed is not None:raise ValueError("choose stdin or argv")
        args.seed=int(sys.stdin.readline().strip())
    if args.seed is None:raise ValueError("seed missing")
    commit=hashlib.sha256(str(args.seed).encode()).hexdigest()
    if args.namespace=="confirm" and args.confirm_commitment!=commit:raise ValueError("independent seed commitment required")
    args.results.mkdir(parents=True,exist_ok=False)
    hseed=seed_for(args.seed,"F02PAIR","history");qseed=seed_for(args.seed,"F02PAIR","question")
    sessions=[ResearchSession(core_path=args.core,model_path=args.model,mode="N-closed",scope="synthetic_world",
                event_width=62,query_width=44,classes=9,max_state_bytes=args.max_state_bytes,max_active_bytes=args.max_active_bytes,
                dependencies=args.dependencies,runtime_paths=args.runtime_paths).initialize() for _ in range(2)]
    try:
        for s in sessions:s.prepare_closed(query_ticks=args.query_ticks,query_elapsed=args.query_elapsed)
        th=time.time_ns();h,t=sample_history(args.namespace,hseed,"F02",entities=4)
        altered=h.events.copy()
        for row in altered:
            e=decode_event(row)
            if e["op"] in ("SET","REVISE","OBSERVATION"):
                row[VALUE]=0;row[VALUE.start+(e["value"]+1)%4]=1
        for s,events in zip(sessions,(h.events,altered)):
            for n,ev in enumerate(events,1):s.observe(ev,event_seq=n)
        hashes=[s.checkpoint()["sha256"] for s in sessions];te=time.time_ns()
        ready=[s.stage_closed_state() for s in sessions]
        # Both sealed state acknowledgements before the ONE shared future question.
        q_created_start=time.time_ns();queries=sample_queries(h,t,qseed,n=1);q=queries.features[0];gold=int(queries.labels[0]);q_created_end=time.time_ns()
        gold_b=int(oracle(altered,q,nvalues=4))
        reports=[s.finish_closed_readout(lambda:q.copy()) for s in sessions]
        qa,qb=(np.asarray(r["result"]["logits"]) for r in reports);pa,pb=int(qa.argmax()),int(qb.argmax())
        checks={"both_sealed_before_world":all(r["sealed"]["sealed_wall_ns"]<=th for r in reports),"both_encoded_before_question":te<=q_created_start,
                "both_restored_before_question":all(z["restored_wall_ns"]<=q_created_start for z in ready),
                "same_current_question_hash":hashlib.sha256(q.tobytes()).hexdigest(),
                "state_hashes_match":hashes==[r["sealed"]["checkpoint_sha256"] for r in reports],
                "both_persistent_unchanged":all(r["result"]["persistent_unchanged"] for r in reports),
                "last_write_modulo_target_changed":gold_b==(gold+1)%4,
                "both_no_unexpected_sealed_reads":all(not [x for x in r["result"]["reads"] if x["phase"] in ("sealed_restore","sealed_query","sealed_idle")] for r in reports),
                "both_no_unexpected_network_attempt":all(not [x for x in r["result"]["network_events"] if x["phase"]!="sealed_probe"] for r in reports)}
        status="PASS" if all(bool(v) for v in checks.values()) else "FAIL"
        result={"status":status,"namespace":args.namespace,"seed_commitment":commit,"model_sha256":filehash(args.model),
                "scope":"paired F02 same exact question; tiny boundary supplement only","checks":checks,"logits":[qa.tolist(),qb.tolist()],
                "predictions":[pa,pb],"gold":[gold,gold_b],"both_correct":pa==gold and pb==gold_b,"changed_class":pa!=pb,
                "changed_logits":not np.allclose(qa,qb),"state_bytes":[r["sealed"]["state_bytes"] for r in reports],
                "max_active_bytes":[r["result"]["active_upper_bytes"] for r in reports],"question_created_start_wall_ns":q_created_start,
                "question_created_end_wall_ns":q_created_end,"world_seed_sha256":hashlib.sha256(str(hseed).encode()).hexdigest(),
                "query_seed_sha256":hashlib.sha256(str(qseed).encode()).hexdigest(),"source_hashes":{p.name:filehash(p) for p in Path(__file__).parent.glob("*.py")}}
        if args.namespace=="diagnostic":result.update(history_seed=hseed,query_seed=qseed)
        for i,r in enumerate(reports):(args.results/f"raw-{i}.json").write_text(json.dumps(r,indent=2))
        (args.results/"SUMMARY.json").write_text(json.dumps(result,indent=2));print(result)
        return int(status!="PASS")
    except Exception as e:
        result={"status":"FAIL","error":str(e),"error_type":type(e).__name__}
        (args.results/"SUMMARY.json").write_text(json.dumps(result,indent=2));print(result)
        return 1
    finally:
        for s in sessions:s.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--core",type=Path,required=True);p.add_argument("--model",type=Path,required=True);p.add_argument("--results",type=Path,required=True)
    p.add_argument("--dependency",dest="dependencies",action="append",type=Path,default=[]);p.add_argument("--runtime-path",dest="runtime_paths",action="append",type=Path,default=[])
    p.add_argument("--seed",type=int);p.add_argument("--seed-stdin",action="store_true");p.add_argument("--namespace",choices=("diagnostic","confirm"),default="diagnostic");p.add_argument("--confirm-commitment")
    p.add_argument("--query-ticks",type=int,default=0);p.add_argument("--query-elapsed",type=float,default=0);p.add_argument("--max-state-bytes",type=int,default=4096);p.add_argument("--max-active-bytes",type=int,default=65536)
    raise SystemExit(run(p.parse_args()))
