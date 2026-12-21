"""Matched context-write D01 sealed representative. Independent state and x-control.
No training; query creation strictly after both modes & two strata snapshots restored.
"""
from __future__ import annotations
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];G35=HERE.parent/"g35_v2"
sys.path[:0]=[str(G35),str(ROOT)]
from harness import ResearchSession,filehash,inference_context,begin_query
from codec import canonical,unpack
from p01_data import sample_history,oracle,truth_gold
from p01_schema import decode_event,query
DEPS=("context_write_matrix.py","role_matrix.py","core.py","deliberation.py")
MODES=("state","x_control");STRATA=("changed_acted","untouched")

def sha_text(x):return hashlib.sha256(str(x).encode()).hexdigest()
def seed_for(seed,i,domain):return int.from_bytes(hashlib.sha256(f"{seed}:sealed-D01:{i}:{domain}".encode()).digest()[:8],"big")
def metadata(path):
    with np.load(path,allow_pickle=False) as z:
        m=json.loads(z["__meta__"].tobytes());shapes={k:(tuple(z[k].shape),str(z[k].dtype)) for k in z.files if k!="__meta__"}
    return m,shapes
def verify_pair(state,control):
    a,sa=metadata(state);b,sb=metadata(control)
    if a["foundation"]["context_mode"]!="state" or b["foundation"]["context_mode"]!="x_control":
        raise ValueError("candidate write mode mismatched")
    na=json.loads(json.dumps(a));nb=json.loads(json.dumps(b))
    na["foundation"].pop("context_mode");nb["foundation"].pop("context_mode")
    if na!=nb or sa!=sb:raise ValueError("matched write architecture or weight shape mismatch")
    return a,b
def candidates(history,truth):
    initial={};acted=set()
    for ev in history.events:
        d=decode_event(ev);kind=d["op"]
        if kind=="SET":initial.setdefault(d["entity"],d["value"])
        elif kind=="TRANSITION":acted.add(d["entity"])
    changed=sorted(e for e in acted if initial.get(e) is not None and truth.values.get(e) is not None and initial[e]!=truth.values[e])
    untouched=sorted(e for e in history.entities if e not in acted and initial.get(e) is not None and truth.values.get(e) is not None)
    return {"changed_acted":changed,"untouched":untouched},initial,acted
def actual_native_history(session,events):
    """Exact same candidate update path without harness checkpoint/restore copies."""
    m=session.core
    with inference_context():
        s=m.initialize(seed=session.seed)
        for e in events:s=m.observe(s,e)
    return m.checkpoint(s)
def logits_native(session,arrays,q):
    with inference_context():
        p=session.core.restore(arrays)
        w=begin_query(session.core,p,q,0)
        return np.asarray(session.core.readout(w),dtype=np.float32).reshape(-1)
def total_cpu():
    return sum(resource.getrusage(k).ru_utime+resource.getrusage(k).ru_stime for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))
def redact(obj):
    if isinstance(obj,list):return [redact(v) for v in obj]
    if isinstance(obj,dict):
        return {k+"_sha256" if k in {"seed","history_seed","question_seed","world","target_entity"} else k:
                sha_text(v) if k in {"seed","history_seed","question_seed","world","target_entity"} else redact(v) for k,v in obj.items()}
    return obj

def run(a):
    if a.seed_stdin:
        if a.seed is not None:raise ValueError("choose stdin or argv seed")
        a.seed=int(sys.stdin.readline().strip())
    if a.seed is None:raise ValueError("seed missing")
    commitment=sha_text(a.seed)
    if a.namespace=="confirm":
        if not a.commit_file or commitment!=Path(a.commit_file).read_text().strip() or commitment!=a.confirm_commitment:raise ValueError("independent D01 commitment required")
        if not a.state_sha256 or not a.control_sha256:raise ValueError("exact frozen candidate SHA required")
    state_path=Path(a.state_model).resolve();control_path=Path(a.control_model).resolve()
    models={"state":state_path,"x_control":control_path}
    hashes={k:filehash(p) for k,p in models.items()}
    if a.state_sha256 and a.state_sha256!=hashes["state"] or a.control_sha256 and a.control_sha256!=hashes["x_control"]:raise ValueError("frozen weight hash mismatch")
    state_meta,control_meta=verify_pair(state_path,control_path)
    if state_meta["kind"] not in ("recurrent","ff","shallow"): # accepted candidate architecture recorded, K0 used here
        raise ValueError("unexpected context model kind")
    core=ROOT/"models"/"deliberation_context.py"
    deps=[ROOT/"models"/x for x in DEPS]+[ROOT/"p01_schema.py"]
    publication=redact if a.namespace=="confirm" else lambda x:x
    a.results.mkdir(exist_ok=False,parents=True)
    files=[core,*deps,ROOT/"p01_data.py",Path(__file__),*(G35/x for x in ("harness.py","worker.py","codec.py","seal.py"))]
    plan={"scope":"D01 matched conditional representative, sealed boundary and direct K0 only","namespace":a.namespace,"seed":a.seed,
          "seed_commitment":commitment,"planned_candidate_cap":8,"accepted_worlds":1,"condition":"D01 4 entities",
          "strata":list(STRATA),"modes":list(MODES),"model_sha256":hashes,"metadata":{MODES[0]:state_meta,MODES[1]:control_meta},
          "source_hashes":{str(p.relative_to(ROOT)):filehash(p) for p in files},"query_ticks":0,"query_elapsed":0,"idle_ticks":0,
          "max_state_bytes":a.max_state_bytes,"max_active_bytes":a.max_active_bytes}
    (a.results/"PLAN.json").write_text(json.dumps(publication(plan),indent=2))
    rejections=[];accepted=None;cpu0=total_cpu();wall0=time.perf_counter()
    for i in range(8):
        sessions={};native={};hashes_by_mode={};stages={}
        try:
            # Four worker processes sealed before the actual world exists.
            for mode in MODES:
                for stratum in STRATA:
                    s=ResearchSession(core_path=core,model_path=models[mode],scope="synthetic_world",mode="N-closed",event_width=62,query_width=44,classes=9,
                       dependencies=deps,runtime_paths=a.runtime_path,max_state_bytes=a.max_state_bytes,max_active_bytes=a.max_active_bytes).initialize()
                    sessions[mode,stratum]=s;s.prepare_closed(query_ticks=0,query_elapsed=0)
            th=time.time_ns();hs=seed_for(a.seed,i,"history");qs=seed_for(a.seed,i,"question")
            h,t=sample_history(a.namespace,hs,"D01",entities=4)
            for mode in MODES:
                s=sessions[mode,STRATA[0]]
                for j,ev in enumerate(h.events,1):s.observe(ev,event_seq=j)
                snap=s.checkpoint();hashes_by_mode[mode]=snap["sha256"]
                # Recompute actual original candidate observe path and compare state bitwise.
                direct=actual_native_history(s,h.events);native[mode]=direct
                if set(direct)!=set(s.core.checkpoint(s.state)) or any(not np.array_equal(direct[k],s.core.checkpoint(s.state)[k]) for k in direct):
                    raise RuntimeError("incremental state disagrees with direct candidate history path")
                sessions[mode,STRATA[1]].restore_verified(snap,expected_watermark=len(h.events))
                if sessions[mode,STRATA[1]].checkpoint()["sha256"]!=snap["sha256"]:raise RuntimeError("matched-stratum state restore mismatch")
            te=time.time_ns()
            for key,s in sessions.items():stages[key]=s.stage_closed_state()
            eligibility,initial,acted=candidates(h,t) # independent evaluator only, after all snapshots acknowledged
            common={"all_sealed_before_world":all(s.channel.sealed["sealed_wall_ns"]<=th for s in sessions.values()),
                    "all_histories_encoded_before_eligibility":all(te<=z["restored_wall_ns"] for z in stages.values()),
                    "all_mode_and_stratum_roundtrip":all(stages[k]["checkpoint_sha256"]==hashes_by_mode[k[0]] for k in stages)}
            if not all(common.values()):raise RuntimeError("sealing order or restored state mismatch")
            if not all(eligibility[k] for k in STRATA):
                rejections.append({"index":i,"history_seed_sha256":sha_text(hs),"num_changed_acted":len(eligibility["changed_acted"]),
                                   "num_untouched":len(eligibility["untouched"]),"reason":"oracle eligibility absent; no current query generated"})
                (a.results/"REJECTIONS.json").write_text(json.dumps(rejections,indent=2))
                continue
            # Current questions first exist HERE, after every independent restore.
            tq0=time.time_ns();rng=np.random.default_rng(qs);selected={}
            for stratum in STRATA:
                target=int(rng.choice(eligibility[stratum]));q=query("VALUE",entity=target);gold=int(truth_gold(t,q,nvalues=h.nvalues))
                if gold!=oracle(h.events,q,nvalues=h.nvalues):raise RuntimeError("simulator and independent replay oracle disagree")
                selected[stratum]={"target_entity":target,"initial_value":int(initial[target]),"gold":gold,"q":q}
            tq1=time.time_ns()
            common["all_restore_before_question"]=all(z["restored_wall_ns"]<=tq0 for z in stages.values())
            common["strata_actually_changed_untouched"]=(selected["changed_acted"]["target_entity"] in acted and selected["changed_acted"]["gold"]!=selected["changed_acted"]["initial_value"] and
                                                       selected["untouched"]["target_entity"] not in acted and selected["untouched"]["gold"]==selected["untouched"]["initial_value"])
            checks={};rows={}
            for (mode,stratum),s in sessions.items():
                target=selected[stratum];q=target["q"];rep=s.finish_closed_readout(lambda:q.copy())
                res=rep["result"];seal=rep["sealed"];actual=np.asarray(res["logits"],dtype=np.float32)
                direct=logits_native(s,native[mode],q)
                key=f"{mode}-{stratum}"
                ch={"checkpoint_hash_exact":seal["checkpoint_sha256"]==hashes_by_mode[mode],"watermark":seal["watermark"]==len(h.events),
                    "native_history_state_exact":True,
                    "native_direct_readout_equal":bool(np.allclose(actual,direct,rtol=1e-6,atol=1e-7)),
                    "query_after_own_restore":rep["query_after_seal"],"query0_no_idle":res["think_calls"]==0 and seal["idle_ticks"]==0,
                    "native_probe_blocked":all(seal["probes"][k]["errno"]==1 for k in ("native_open","native_socket","native_dup_stdin")),
                    "file_network_clean":not any(x["phase"] in ("sealed_restore","sealed_idle","sealed_query") for x in res["reads"]) and not any(x["phase"]!="sealed_probe" for x in res["network_events"]),
                    "persistent_unchanged":res["persistent_unchanged"] and seal["state_bytes"]<=a.max_state_bytes and res["active_upper_bytes"]<=a.max_active_bytes}
                checks[key]=ch
                pred=int(actual.argmax());rows[key]={"mode":mode,"stratum":stratum,"target_entity":target["target_entity"],"initial_value":target["initial_value"],
                         "gold":target["gold"],"prediction":pred,"correct":pred==target["gold"],"obsolete_old_answer":stratum=="changed_acted" and pred==target["initial_value"],
                         "query_hash":hashlib.sha256(q.tobytes()).hexdigest(),"logits":actual.tolist(),"native_logits":direct.tolist(),
                         "state_bytes":seal["state_bytes"],"active_declared_upper_bytes":res["active_upper_bytes"],"worker_peak_rss_kib":rep["peak_rss_kib"],
                         "worker_compute_ms":res["model_compute_ns"]/1e6,"model_sha256":rep["model_sha256"]}
                (a.results/f"raw-{key}.json").write_text(json.dumps(rep,indent=2))
            common["same_query_cross_mode"]=all(rows[f"state-{k}"]["query_hash"]==rows[f"x_control-{k}"]["query_hash"] for k in STRATA)
            accepted={"index":i,"history_seed":hs,"question_seed":qs,"world":h.world,"events":len(h.events),
                      "th_wall_ns":th,"encoded_wall_ns":te,"question_start_wall_ns":tq0,"question_end_wall_ns":tq1,
                      "common_checks":common,"arm_checks":checks,"arms":rows,"state_hashes":hashes_by_mode,
                      "status":"PASS" if all(common.values()) and all(all(x.values()) for x in checks.values()) else "FAIL"}
            break
        except Exception as exc:
            accepted={"index":i,"status":"FAIL","error_type":type(exc).__name__,"error":str(exc)}
            break
        finally:
            for s in sessions.values():s.close()
    result=accepted or {"status":"PARTIAL","reason":"eligible world cap exhausted; no target query produced"}
    if any(filehash(p)!=hashes[k] for k,p in models.items()):raise RuntimeError("candidate changed during evaluation")
    (a.results/"ROWS.json").write_text(json.dumps(publication(result),indent=2))
    (a.results/"REJECTIONS.json").write_text(json.dumps(rejections,indent=2))
    arms=result.get("arms",{})
    summary={"status":result["status"],"scope":"one predeclared conditional representative D01 paired boundary; not full gate or proof of dynamics generalization",
             "readouts":len(arms),"correct":sum(x["correct"] for x in arms.values()),"rejected_worlds":len(rejections),
             "state_sha256":hashes["state"],"control_sha256":hashes["x_control"],"state_bytes":max((x["state_bytes"] for x in arms.values()),default=None),
             "active_declared_upper_max":max((x["active_declared_upper_bytes"] for x in arms.values()),default=None),
             "peak_child_rss_kib":max((x["worker_peak_rss_kib"] for x in arms.values()),default=None),
             "cpu_seconds_total":total_cpu()-cpu0,"wall_seconds":time.perf_counter()-wall0,"plan_sha256":filehash(a.results/"PLAN.json"),
             "rows_sha256":filehash(a.results/"ROWS.json"),"outcomes":{k:{n:v[n] for n in ("prediction","gold","correct","obsolete_old_answer")} for k,v in arms.items()}}
    (a.results/"SUMMARY.json").write_text(json.dumps(summary,indent=2));print(summary,flush=True)
    return int(summary["status"]!="PASS")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--state-model",type=Path,required=True);p.add_argument("--control-model",type=Path,required=True)
    p.add_argument("--state-sha256");p.add_argument("--control-sha256");p.add_argument("--results",type=Path,required=True)
    p.add_argument("--namespace",choices=("confirm","diagnostic"),required=True);p.add_argument("--seed",type=int);p.add_argument("--seed-stdin",action="store_true")
    p.add_argument("--confirm-commitment");p.add_argument("--commit-file",type=Path)
    p.add_argument("--runtime-path",type=Path,action="append",default=[]);p.add_argument("--max-state-bytes",type=int,default=1024);p.add_argument("--max-active-bytes",type=int,default=8192)
    raise SystemExit(run(p.parse_args()))
