"""Independent G35 representative strong-boundary protocol, no training.
Multiple fresh closed workers for a single history and same future question.
"""
from __future__ import annotations
import argparse,hashlib,json,resource,statistics,sys,time
from pathlib import Path
import numpy as np
from harness import ResearchSession,filehash,inference_context,begin_query
from codec import canonical,unpack
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
# Truth/evaluator retained exclusively in parent.
from p01_data import sample_history,sample_queries,oracle

# Fixed representative cases, not selected by correctness. Distinguishing stratum
# and gate scoring at scale are independent confirm_g35.py/confirm_strata.py jobs.
QUERY_CASES=(("F05_COMB",4,0),("D03_COMB",4,0),("TRANSFER",4,0),("F02",4,0))
IDLE_CASES=(("F04",4,32),("F02",4,0),("F05_COMB",4,0))
def arm(query_ticks=0,query_elapsed=0,idle_ticks=0,idle_elapsed=0,idle_freeze=False):
    return dict(query_ticks=query_ticks,query_elapsed=query_elapsed,idle_ticks=idle_ticks,idle_elapsed=idle_elapsed,idle_freeze=idle_freeze)
def arms_for(mode,index):
    if mode=="query":
        a={"K0":arm(),"K8":arm(query_ticks=8)}
        if index==0:a["K8_repeat"]=dict(a["K8"])
    elif mode=="shallow":
        a={"K0":arm()}
        if index==0:a["K0_repeat"]=dict(a["K0"])
    elif mode=="idle":
        a={"clock_only":arm(query_elapsed=16,idle_elapsed=16),
           "idle4":arm(query_elapsed=16,idle_ticks=4,idle_elapsed=16),
           "frozen4":arm(query_elapsed=16,idle_ticks=4,idle_elapsed=16,idle_freeze=True)}
        if index==0:a["idle4_repeat"]=dict(a["idle4"])
    else:raise ValueError(mode)
    return a
def seed_for(seed,f,domain):
    return int.from_bytes(hashlib.sha256(f"{seed}:sealed-G35:{f}:0:{domain}".encode()).digest()[:8],"big")
def hstr(x):return hashlib.sha256(str(x).encode()).hexdigest()
def current_cpu():
    vals=[resource.getrusage(who) for who in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return sum(z.ru_utime+z.ru_stime for z in vals)
def redact(value):
    # Confirm seed and derived IDs not public before independent reveal.
    if isinstance(value,list):return [redact(x) for x in value]
    if isinstance(value,dict):
        return {k+"_sha256" if k in ("seed","history_seed","question_seed","world") else k:
                hstr(v) if k in ("seed","history_seed","question_seed","world") else redact(v) for k,v in value.items()}
    return value

def trusted_reference(s,snap,q,config):
    core=s.core
    a,_,_=unpack(snap,model_sha256=s.model_sha256,profile_sha256=s.profile_sha256,scope=s.scope,max_bytes=s.max_state_bytes)
    with inference_context():
        state=core.restore(a)
        if config["idle_ticks"] or config["idle_elapsed"]:
            if config["idle_freeze"]:state=core.advance(state,config["idle_elapsed"],config["idle_ticks"],freeze=True)
            else:state=core.advance(state,config["idle_elapsed"],config["idle_ticks"])
        # Two independent queries from actual same numeric state: one aggregate
        # think(K) mirrors batch evaluator; one repeated think(1) mirrors sealed.
        reference=[]
        for stepwise in (False,True):
            work=begin_query(core,core.restore(core.checkpoint(state)),q,config["query_elapsed"])
            if stepwise:
                for _ in range(config["query_ticks"]):work=core.think(work,1)
            else:work=core.think(work,config["query_ticks"])
            reference.append(np.asarray(core.readout(work),dtype=np.float32).reshape(-1))
    return reference

def run(args):
    if args.seed_stdin:
        if args.seed is not None:raise ValueError("choose seed stdin OR argv")
        args.seed=int(sys.stdin.readline().strip())
    if args.seed is None:raise ValueError("seed missing")
    commitment=hstr(args.seed)
    if args.namespace=="confirm":
        if args.smoke:raise ValueError("no reduced smoke plan in confirmation")
        if commitment!=(ROOT/"prereg/blind_seed_g35.sha256").read_text().strip() or commitment!=args.confirm_commitment:raise ValueError("independent G35 secret commitment mismatch")
        if not args.model_sha256:raise ValueError("confirm requires exact frozen model SHA")
    model_sha=filehash(args.model)
    if args.model_sha256 and model_sha!=args.model_sha256:raise ValueError("candidate SHA mismatch")
    args.results.mkdir(exist_ok=False,parents=True)
    core_sha=filehash(args.core);cases=IDLE_CASES if args.mode=="idle" else QUERY_CASES
    if args.smoke:cases=cases[:1]
    source_hashes={p.name:filehash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    plan={"phase":"G35 representative OS boundary, not capability gate","mode":args.mode,"namespace":args.namespace,"seed":args.seed,
          "seed_commitment":commitment,"model_sha256":model_sha,"core_sha256":core_sha,"source_hashes":source_hashes,
          "dependencies":{Path(p).name:filehash(p) for p in args.dependency},
          "generator_sha256":filehash(ROOT/"p01_data.py"),"schema_sha256":filehash(ROOT/"p01_schema.py"),
          "persistent_budget":args.max_state_bytes,"active_declared_budget":args.max_active_bytes,
          "cases":[{"family":f,"entities":n,"distractors":d,"history_seed":seed_for(args.seed,f,"history"),
                    "question_seed":seed_for(args.seed,f,"question"),"arms":arms_for(args.mode,i)} for i,(f,n,d) in enumerate(cases)]}
    publication=redact if args.namespace=="confirm" else lambda x:x
    (args.results/"PLAN.json").write_text(json.dumps(publication(plan),indent=2))
    start=time.perf_counter();cpu0=current_cpu();rows=[]
    for i,row in enumerate(plan["cases"]):
        r=dict(row);sessions={};s0=None
        try:
            # Every independent query lane sealed before the fresh world exists.
            for name,conf in row["arms"].items():
                s=ResearchSession(core_path=args.core,model_path=args.model,mode="N-closed",scope="synthetic_world",
                    event_width=62,query_width=44,classes=9,max_state_bytes=args.max_state_bytes,max_active_bytes=args.max_active_bytes,
                    dependencies=args.dependency,runtime_paths=args.runtime_path).initialize()
                sessions[name]=s;s.prepare_closed(**conf)
            th=time.time_ns()
            h,t=sample_history(args.namespace,row["history_seed"],row["family"],entities=row["entities"],distractors=row["distractors"])
            s0=next(iter(sessions.values()))
            # Single true history encoding, then independently verified numerical snapshot restoration.
            for j,ev in enumerate(h.events,1):s0.observe(ev,event_seq=j)
            snap=s0.checkpoint()
            for s in list(sessions.values())[1:]:s.restore_verified(snap,expected_watermark=len(h.events))
            all_hashes=[s.checkpoint()["sha256"] for s in sessions.values()]
            te=time.time_ns()
            ready={name:s.stage_closed_state() for name,s in sessions.items()}
            tq0=time.time_ns();qs=sample_queries(h,t,row["question_seed"],n=1);q=qs.features[0].copy();gold=int(qs.labels[0]);tq1=time.time_ns()
            b2=int(oracle(h.events,q,nvalues=h.nvalues))
            common={"all_sealed_before_world":all(s.channel.sealed["sealed_wall_ns"]<=th for s in sessions.values()),
                    "all_states_identical_pre_idle":all(x==snap["sha256"] for x in all_hashes),
                    "encoded_before_question":te<=tq0,"all_restore_and_idle_before_question":all(z["restored_wall_ns"]<=tq0 for z in ready.values()),
                    "truth_oracle_agree":b2==gold}
            outputs={};checks={};reports={}
            for name,s in sessions.items():
                conf=row["arms"][name];rep=s.finish_closed_readout(lambda:q.copy());reports[name]=rep
                seal=rep["sealed"];res=rep["result"];actual=np.asarray(res["logits"],dtype=np.float32)
                aggregate,stepwise=trusted_reference(s,snap,q,conf)
                ch={"state_hash_match":seal["checkpoint_sha256"]==snap["sha256"],"watermark_match":seal["watermark"]==len(h.events),
                    "query_after_own_restore":rep["query_after_seal"],"native_probe_blocked":all(seal["probes"][k]["errno"]==1 for k in ("native_open","native_socket","native_dup_stdin")),
                    "worker_aggregate_reference":bool(np.allclose(actual,aggregate,rtol=1e-6,atol=1e-7)),
                    "worker_stepwise_reference":bool(np.allclose(actual,stepwise,rtol=1e-6,atol=1e-7)),
                    "persistent_unchanged_in_query":res["persistent_unchanged"],"tick_count_exact":res["think_calls"]==conf["query_ticks"],
                    "query_clock_exact":res["query_elapsed_fixed"]==conf["query_elapsed"],
                    "idle_budget_exact":all(seal[k]==conf[k] for k in ("idle_ticks","idle_elapsed","idle_freeze")),
                    "declared_capacity_ok":seal["state_bytes"]<=args.max_state_bytes and res["active_upper_bytes"]<=args.max_active_bytes,
                    "no_unexpected_sealed_file_attempt":not any(x["phase"] in ("sealed_restore","sealed_idle","sealed_query") for x in res["reads"]),
                    "no_unexpected_network_attempt":not any(x["phase"]!="sealed_probe" for x in res["network_events"])}
                if conf["idle_freeze"] or conf["idle_ticks"]==0:ch["no_idle_updates_hash_unchanged"]=seal["idle_before_sha"]==seal["idle_after_sha"]
                checks[name]=ch
                outputs[name]={"logits":actual.tolist(),"predicted":int(actual.argmax()),"correct":int(actual.argmax())==gold,
                               "query_changed_ticks":res["query_hash_changed_ticks"],"idle_changed_state":seal["idle_before_sha"]!=seal["idle_after_sha"],
                               "active_declared_upper_bytes":res["active_upper_bytes"],"persistent_state_bytes":seal["state_bytes"],
                               "scratch_bytes":max(z["query_scratch_bytes"] for z in res["capacities"]),"peak_rss_kib":rep["peak_rss_kib"],
                               "model_compute_ms":res["model_compute_ns"]/1e6,"wall_s":rep["wall_ns"]/1e9}
                (args.results/f"raw-{i:02d}-{name}.json").write_text(json.dumps(rep,indent=2))
            # Repeated identical q independently restored (not consecutive query contamination).
            for arm_name in outputs:
                if arm_name.endswith("_repeat"):
                    orig=arm_name[:-7];common["repeat_exact_"+orig]=bool(np.array_equal(outputs[orig]["logits"],outputs[arm_name]["logits"]))
            r.update(status="PASS" if all(common.values()) and all(all(ch.values()) for ch in checks.values()) else "FAIL",
                     checks=checks,common_checks=common,outputs=outputs,world=h.world,gold=gold,query_hash=hashlib.sha256(q.tobytes()).hexdigest(),
                     th_wall_ns=th,encoded_wall_ns=te,question_start_wall_ns=tq0,question_end_wall_ns=tq1,
                     original_state_sha=snap["sha256"],checkpoint_wire_bytes=len(canonical(snap)),profile_sha256=s0.profile_sha256,model_sha256=s0.model_sha256)
        except Exception as exc:r.update(status="FAIL",error_type=type(exc).__name__,error=str(exc))
        finally:
            for s in sessions.values():s.close()
        rows.append(r); (args.results/"ROWS.json").write_text(json.dumps(publication(rows),indent=2))
        print(i,row["family"],r["status"],{name:o["predicted"] for name,o in r.get("outputs",{}).items()},flush=True)
    if filehash(args.model)!=model_sha or filehash(args.core)!=core_sha:raise RuntimeError("candidate changed during evaluation")
    allouts=[z for r in rows for z in r.get("outputs",{}).values()]
    arm_accuracies={name:{"correct":sum(r["outputs"][name]["correct"] for r in rows if name in r.get("outputs",{})),
                         "scored":sum(name in r.get("outputs",{}) for r in rows)} for name in sorted({name for r in rows for name in r.get("outputs",{})})}
    report={"status":"PASS" if len(rows)==len(cases) and all(r["status"]=="PASS" for r in rows) else "PARTIAL" if any(r["status"]=="PASS" for r in rows) else "FAIL",
            "scope":"sealed representative paired boundary, not G3/G4/G5 confirmation sample-size gate; native preseal PARTIAL",
            "cases":len(rows),"case_boundary_pass":sum(r["status"]=="PASS" for r in rows),
            "readouts":len(allouts),"arm_accuracies":arm_accuracies,
            "repeat_cases":sum(any(k.startswith("repeat_exact") for k in r.get("common_checks",{})) for r in rows),
            "repeat_passes":sum(any(k.startswith("repeat_exact") and v for k,v in r.get("common_checks",{}).items()) for r in rows),
            "cpu_seconds_total":current_cpu()-cpu0,"wall_seconds":time.perf_counter()-start,"parent_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "peak_child_rss_kib":max((z["peak_rss_kib"] for z in allouts),default=None),"declared_active_upper_max":max((z["active_declared_upper_bytes"] for z in allouts),default=None),
            "max_persistent_bytes":max((z["persistent_state_bytes"] for z in allouts),default=None),"median_worker_model_compute_ms":statistics.median(z["model_compute_ms"] for z in allouts) if allouts else None,
            "plan_sha256":filehash(args.results/"PLAN.json"),"rows_sha256":filehash(args.results/"ROWS.json")}
    (args.results/"SUMMARY.json").write_text(json.dumps(report,indent=2));print(report,flush=True);return int(report["status"]!="PASS")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("query","shallow","idle"),required=True)
    p.add_argument("--core",type=Path,required=True);p.add_argument("--model",type=Path,required=True);p.add_argument("--model-sha256")
    p.add_argument("--dependency",type=Path,action="append",default=[]);p.add_argument("--runtime-path",type=Path,action="append",default=[])
    p.add_argument("--results",type=Path,required=True);p.add_argument("--max-state-bytes",type=int,default=1024);p.add_argument("--max-active-bytes",type=int,default=8192)
    p.add_argument("--namespace",choices=("confirm","diagnostic"),required=True);p.add_argument("--seed",type=int);p.add_argument("--seed-stdin",action="store_true");p.add_argument("--confirm-commitment")
    p.add_argument("--smoke",action="store_true",help="first diagnostic case only; never confirmation")
    raise SystemExit(run(p.parse_args()))
