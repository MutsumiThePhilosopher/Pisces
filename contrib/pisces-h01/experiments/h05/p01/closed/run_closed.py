"""P0.1 strong-boundary representative sample runner, no training or tuning."""
from __future__ import annotations
import argparse,hashlib,json,platform,resource,sys,time
from pathlib import Path
import numpy as np
from harness import ResearchSession,filehash,inference_context,begin_query
from codec import canonical

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
# Only trusted evaluator parent imports world generator; closed worker never gets code or labels.
import p01_data as data

CONDITIONS=(
    ("F01",1,0),("F02",4,0),("F03",4,0),("F04",4,32),
    ("F05_COMB",4,0),("D02_RULE",4,0),("TRANSFER",4,0),
)
PLANS={"g12":CONDITIONS[:4],"advanced":CONDITIONS[4:],"all":CONDITIONS}
def seed_for(seed, condition, stage):
    return int.from_bytes(hashlib.sha256(f"{seed}:sealed:{condition}:0:{stage}".encode()).digest()[:8],"big")

def run(args):
    if args.namespace=="confirm" and args.plan not in ("g12","advanced"):raise ValueError("confirm requires one registered gate family plan")
    conditions=PLANS[args.plan]
    args.results.mkdir(exist_ok=False,parents=True)
    if args.seed_stdin:
        if args.seed is not None:raise ValueError("choose stdin OR argv seed")
        args.seed=int(sys.stdin.readline().strip())
    if args.seed is None:raise ValueError("seed required")
    model_sha=filehash(args.model);core_sha=filehash(args.core)
    source_hashes={str(p.relative_to(HERE)):filehash(p) for p in sorted(HERE.glob("*.py"))}
    seed_commitment=hashlib.sha256(str(args.seed).encode()).hexdigest()
    if args.namespace=="confirm" and not args.confirm_commitment:
        raise ValueError("reviewer commitment required for confirm; no implicit confirmation")
    if args.confirm_commitment and args.confirm_commitment!=seed_commitment:raise ValueError("independent seed commitment mismatch")
    plan={"experiment":"P0.1 strong sealed representative protocol","mode":"N-closed","namespace":args.namespace,"plan":args.plan,
          "seed_commitment":seed_commitment,"seed":args.seed,"core_sha256":core_sha,"model_sha256":model_sha,
          "fixed_query_ticks":args.query_ticks,"fixed_query_elapsed":args.query_elapsed,"fixed_idle_ticks":args.idle_ticks,"fixed_idle_elapsed":args.idle_elapsed,
          "conditions":[{"family":f,"entities":e,"distractors":d,"history_seed":seed_for(args.seed,f,"history"),"question_seed":seed_for(args.seed,f,"question")} for f,e,d in conditions],
          "model_capacity":{"max_persistent_bytes":args.max_state_bytes,"max_active_bytes":args.max_active_bytes},
          "dependencies":{Path(p).name:filehash(p) for p in args.dependencies},
          "generator_sha256":filehash(ROOT/"p01_data.py"),"schema_sha256":filehash(ROOT/"p01_schema.py"),
          "harness_source_hashes":source_hashes}
    def publication(obj):
        if args.namespace!="confirm":return obj
        # Keep actual secret and derived world/query seeds away from training-visible artifacts.
        d=json.loads(json.dumps(obj))
        def walk(x):
            if isinstance(x,list):return [walk(v) for v in x]
            if isinstance(x,dict):
                out={}
                for k,v in x.items():
                    if k in ("seed","history_seed","question_seed","world"):out[k+"_sha256"]=hashlib.sha256(str(v).encode()).hexdigest()
                    else:out[k]=walk(v)
                return out
            return x
        return walk(d)
    (args.results/"PLAN.json").write_text(json.dumps(publication(plan),indent=2))
    start=time.perf_counter();cpu_start=(resource.getrusage(resource.RUSAGE_SELF),resource.getrusage(resource.RUSAGE_CHILDREN));rows=[]
    for i,row in enumerate(plan["conditions"]):
        r=dict(row)
        s=None
        try:
            s=ResearchSession(core_path=args.core,model_path=args.model,mode="N-closed",scope="synthetic_world",
                max_state_bytes=args.max_state_bytes,max_active_bytes=args.max_active_bytes,
                dependencies=args.dependencies,runtime_paths=args.runtime_paths,event_width=62,query_width=44,classes=9).initialize()
            s.prepare_closed(query_ticks=args.query_ticks,query_elapsed=args.query_elapsed,idle_ticks=args.idle_ticks,idle_elapsed=args.idle_elapsed)
            th=time.time_ns()
            h,t=data.sample_history(args.namespace,row["history_seed"],row["family"],entities=row["entities"],distractors=row["distractors"])
            for n,ev in enumerate(h.events,1):s.observe(ev,event_seq=n)
            snap=s.checkpoint();te=time.time_ns();holder={}
            def current_question():
                qs=data.sample_queries(h,t,row["question_seed"],n=1)
                holder["question"]=qs.features[0].copy();holder["label"]=int(qs.labels[0]);return qs.features[0]
            rep=s.closed_readout(current_question)
            # Actual identical numeric states, same operation count, no hidden solver.
            q=holder["question"]
            with inference_context():
                ref=s.core.restore(s.core.checkpoint(s.state))
                if args.idle_ticks or args.idle_elapsed:ref=s.core.advance(ref,args.idle_elapsed,args.idle_ticks)
                work=begin_query(s.core,ref,q,args.query_elapsed)
                for _ in range(args.query_ticks):work=s.core.think(work,1)
                logits=np.asarray(s.core.readout(work),dtype=np.float32).reshape(-1)
            actual=np.asarray(rep["result"]["logits"],dtype=np.float32)
            seal=rep["sealed"];res=rep["result"]
            unexpected_files=[x for x in res["reads"] if x["phase"] in ("sealed_restore","sealed_idle","sealed_query")]
            unexpected_network=[x for x in res["network_events"] if x["phase"]!="sealed_probe"]
            checks={"seal_before_history":seal["sealed_wall_ns"]<=th,"encode_before_query":te<=rep["query_started_wall_ns"],
                    "query_after_restore_and_idle":rep["query_after_seal"],"roundtrip_checkpoint":seal["checkpoint_sha256"]==snap["sha256"],
                    "watermark":seal["watermark"]==len(h.events),"native_probe_blocked":all(seal["probes"][k]["errno"]==1 for k in ("native_open","native_socket","native_dup_stdin")),
                    "model_output_equal":bool(np.allclose(logits,actual,rtol=1e-6,atol=1e-7)),
                    "persistent_unchanged_in_query":res["persistent_unchanged"],"declared_capacity_ok":seal["state_bytes"]<=args.max_state_bytes and res["active_upper_bytes"]<=args.max_active_bytes,
                    "think_budget":res["think_calls"]==args.query_ticks,"no_unexpected_sealed_file_attempt":not unexpected_files,"no_unexpected_network_attempt":not unexpected_network}
            if filehash(args.model)!=model_sha or filehash(args.core)!=core_sha:raise RuntimeError("candidate changed during evaluation")
            expected=holder["label"];pred=int(actual.argmax())
            r.update(status="PASS" if all(checks.values()) else "FAIL",checks=checks,watermark=len(h.events),world=h.world,
                     expected=expected,pred=pred,correct=expected==pred,logits=actual.tolist(),state_bytes=seal["state_bytes"],checkpoint_wire_bytes=len(canonical(snap)),
                     conservative_active_upper_bytes=res["active_upper_bytes"],query_scratch_bytes_max=max(z["query_scratch_bytes"] for z in res["capacities"]),
                     query_changed_ticks=res["query_hash_changed_ticks"],state_sha=snap["sha256"],profile_sha256=s.profile_sha256,model_sha256=s.model_sha256,
                     wall_s=rep["wall_ns"]/1e9,model_compute_ms=res["model_compute_ns"]/1e6,readout_with_measurement_ms=res["readout_ns"]/1e6,
                     peak_rss_kib=rep["peak_rss_kib"],audit_events=len(res["reads"]),history_started_wall_ns=th,encoded_wall_ns=te)
            (args.results/f"raw-{i:02d}.json").write_text(json.dumps(rep,indent=2))
        except Exception as e:r.update(status="FAIL",error_type=type(e).__name__,error=str(e))
        finally:
            if s is not None:s.close()
        rows.append(r)
        (args.results/"rows.json").write_text(json.dumps(publication(rows),indent=2))
        print(i,row["family"],r["status"],r.get("pred"),r.get("expected"),flush=True)
    passed=sum(x["status"]=="PASS" for x in rows);scored=[x for x in rows if "correct" in x]
    result={"status":"PASS" if passed==len(conditions) else "PARTIAL" if passed else "FAIL","scope":"G8 scoped enrolled samples only; native preseal audit remains PARTIAL; scores not a full gate-confirmation set",
            "boundary_count":passed,"cases":len(rows),"scored":len(scored),"correct":sum(x["correct"] for x in scored),"wall_s":time.perf_counter()-start,
            "cpu_seconds_total":sum((resource.getrusage(who).ru_utime+resource.getrusage(who).ru_stime)-(base.ru_utime+base.ru_stime) for who,base in zip((resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN),cpu_start)),
            "parent_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"python":sys.version,"numpy":np.__version__,"platform":platform.platform(),
            "plan_sha256":filehash(args.results/"PLAN.json"),"rows_sha256":filehash(args.results/"rows.json")}
    (args.results/"SUMMARY.json").write_text(json.dumps(result,indent=2));print(result,flush=True)
    return int(passed!=len(conditions))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--core",type=Path,required=True);ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--dependency",dest="dependencies",action="append",type=Path,default=[])
    ap.add_argument("--runtime-path",dest="runtime_paths",action="append",type=Path,default=[],help="explicit approved installed package root, metadata lock checked")
    ap.add_argument("--results",type=Path,required=True);ap.add_argument("--namespace",choices=("diagnostic","confirm"),default="diagnostic")
    ap.add_argument("--plan",choices=tuple(PLANS),default="all");ap.add_argument("--seed",type=int);ap.add_argument("--seed-stdin",action="store_true");ap.add_argument("--confirm-commitment")
    ap.add_argument("--query-ticks",type=int,default=0);ap.add_argument("--query-elapsed",type=float,default=0);ap.add_argument("--idle-ticks",type=int,default=0);ap.add_argument("--idle-elapsed",type=float,default=0)
    ap.add_argument("--max-state-bytes",type=int,default=4096);ap.add_argument("--max-active-bytes",type=int,default=65536)
    raise SystemExit(run(ap.parse_args()))
