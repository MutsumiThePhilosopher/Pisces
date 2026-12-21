"""Fixed prereg representative, actual trained custom context fast; not full G7 gate."""
from __future__ import annotations
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];BASE=HERE.parent/"g35_v2"
sys.path[:0]=[str(BASE),str(ROOT)]
from harness import ResearchSession,filehash,inference_context,begin_query
from p01.env.plastic_support import sample_support,sample_queries_after_encoding,world_hash
CASES=(("confirm_iid","association",("old","new_seen")),("confirm_combo","affine",("old","new_seen","new_unseen")))
def sha(x):return hashlib.sha256(str(x).encode()).hexdigest()
def draw(seed,i,domain):return int.from_bytes(hashlib.sha256(f"{seed}:sealed-G7:{i}:{domain}".encode()).digest()[:8],"big")
def cpu():return sum(resource.getrusage(k).ru_utime+resource.getrusage(k).ru_stime for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))
def run(a):
    seed=int(sys.stdin.readline().strip()) if a.seed_stdin else a.seed
    if seed is None:raise ValueError("seed required")
    commit=sha(seed)
    if a.namespace=="confirm" and (commit!=a.commitment or commit!=(ROOT/"prereg/blind_seed_custom_g7_repair.sha256").read_text().strip()):
        raise ValueError("independent seed commitment mismatch")
    model=a.model.resolve();mh=filehash(model)
    if mh!=a.model_sha256:raise ValueError("frozen weight hash mismatch")
    adapter=HERE/"adapter.py";deps=[ROOT/"p01/models"/x for x in ("context_fast.py","custom_fast.py")]+[ROOT/"p01_schema.py"]
    files=[adapter,*deps,ROOT/"p01/env/plastic_support.py",Path(__file__),*(BASE/x for x in ("harness.py","worker.py","seal.py","codec.py"))]
    a.results.mkdir(exist_ok=False,parents=True)
    plan={"namespace":a.namespace,"seed_commitment":commit,"model_sha256":mh,"cases":CASES,"distractors":8,"K":0,
          "source_hashes":{str(x.relative_to(ROOT)):filehash(x) for x in files},"max_state_bytes":1024,"max_active_bytes":8192}
    (a.results/"PLAN.json").write_text(json.dumps(plan,indent=2))
    rows=[];c0=cpu();w0=time.perf_counter()
    for i,(split,mode,strata) in enumerate(CASES):
        sessions={}
        try:
            for st in strata:
                s=ResearchSession(core_path=adapter,model_path=model,scope="synthetic_world",mode="N-closed",dependencies=deps,runtime_paths=a.runtime_path,
                                  max_state_bytes=1024,max_active_bytes=8192).initialize()
                sessions[st]=s;s.prepare_closed(query_ticks=0)
            th=time.time_ns();w=sample_support(split if a.namespace=="confirm" else "diagnostic",draw(seed,i,"history"),mode,8)
            events=np.concatenate([w.old,w.support],axis=0)
            s=sessions[strata[0]]
            for j,x in enumerate(events,1):s.observe(x,event_seq=j)
            snap=s.checkpoint()
            # Actual original candidate path directly, no harness serialization copies.
            import torch
            with torch.no_grad():
                native=s.core.native;direct=native.initialize()
                for e in events:direct=native.observe(direct,torch.from_numpy(e.copy().reshape(1,-1)))
            if not np.array_equal(native.checkpoint(direct)["P"],s.core.checkpoint(s.state)["P"]):
                raise RuntimeError("direct history state mismatch")
            for st in strata[1:]:sessions[st].restore_verified(snap,expected_watermark=len(events))
            te=time.time_ns();staged={st:s.stage_closed_state() for st,s in sessions.items()}
            tq=time.time_ns();qq=sample_queries_after_encoding(w,draw(seed,i,"question"));tq1=time.time_ns()
            common={"seal_before_world":all(s.channel.sealed["sealed_wall_ns"]<=th for s in sessions.values()),
                    "all_history_encoded_before_restore":all(te<=z["restored_wall_ns"] for z in staged.values()),
                    "all_restore_before_question":all(z["restored_wall_ns"]<=tq for z in staged.values()),
                    "checkpoint_exact_all":all(z["checkpoint_sha256"]==snap["sha256"] for z in staged.values()),"actual_native_history_parity":True}
            for st,s in sessions.items():
                j=qq.strata.index(st);q=qq.features[j];gold=int(qq.truth_after[j])
                rep=s.finish_closed_readout(lambda:q.copy())
                z=rep["sealed"];r=rep["result"];actual=np.asarray(r["logits"],np.float32)
                with torch.no_grad():
                    work=native.begin_query(direct,torch.from_numpy(q.copy().reshape(1,-1)))
                    ref=native.readout_tensor(native.think(work,0)).numpy().reshape(-1)
                chk={**common,"direct_native_logits_equal":bool(np.allclose(actual,ref,rtol=1e-6,atol=1e-7)),
                     "query_after_own_restore":rep["query_after_seal"],"actual_zero_extra_ticks":r["think_calls"]==0 and z["idle_ticks"]==0,
                     "probes_denied":all(z["probes"][k]["errno"]==1 for k in ("native_open","native_socket","native_dup_stdin")),
                     "no_postseal_reads_or_network":not any(x["phase"] in ("sealed_restore","sealed_idle","sealed_query") for x in r["reads"]) and not any(x["phase"]!="sealed_probe" for x in r["network_events"]),
                     "persistent_unchanged":r["persistent_unchanged"],"exact_P_capacity":z["state_bytes"]==1024 and r["active_upper_bytes"]<=8192}
                row={"case":mode,"split":w.split,"stratum":st,"history_sha256":world_hash(w),"checkpoint_sha256":snap["sha256"],
                     "query_sha256":hashlib.sha256(q.tobytes()).hexdigest(),"gold":gold,"prediction":int(actual.argmax()),"correct":actual.argmax()==gold,
                     "checks":chk,"state_bytes":z["state_bytes"],"active_upper_bytes":r["active_upper_bytes"],"peak_rss_kib":rep["peak_rss_kib"],
                     "compute_ms":r["model_compute_ns"]/1e6,"logits":actual.tolist(),"native_logits":ref.tolist(),"model_sha256":mh,
                     "status":"PASS" if all(chk.values()) else "FAIL"}
                row["correct"]=bool(row["correct"]);rows.append(row)
                (a.results/f"raw-{mode}-{st}.json").write_text(json.dumps(rep,indent=2))
        except Exception as e:
            rows.append({"case":mode,"status":"FAIL","error":str(e),"error_type":type(e).__name__})
        finally:
            for s in sessions.values():s.close()
    (a.results/"ROWS.json").write_text(json.dumps(rows,indent=2))
    summary={"status":"PASS" if len(rows)==5 and all(r["status"]=="PASS" for r in rows) else "FAIL",
             "scope":"representative sealed custom G7 only; independent full G7 batch separate, original CMM/Plastic CTM NOT_RUN",
             "readouts":sum("prediction" in r for r in rows),"correct":sum(r.get("correct",False) for r in rows),
             "model_sha256":mh,"rows_sha256":filehash(a.results/"ROWS.json"),"plan_sha256":filehash(a.results/"PLAN.json"),
             "cpu_seconds":cpu()-c0,"wall_seconds":time.perf_counter()-w0}
    (a.results/"SUMMARY.json").write_text(json.dumps(summary,indent=2));print(summary)
    return int(summary["status"]!="PASS")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",type=Path,required=True);p.add_argument("--model-sha256",required=True)
    p.add_argument("--results",type=Path,required=True);p.add_argument("--namespace",choices=("confirm","diagnostic"),required=True)
    p.add_argument("--seed",type=int);p.add_argument("--seed-stdin",action="store_true");p.add_argument("--commitment")
    p.add_argument("--runtime-path",type=Path,action="append",default=[])
    raise SystemExit(run(p.parse_args()))
