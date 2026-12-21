"""Verify and aggregate G35 SEALED representative records; capability gates separate."""
import argparse,hashlib,json,statistics
from pathlib import Path
import numpy as np
from run_g35 import ROOT,QUERY_CASES,IDLE_CASES,arms_for,filehash
HERE=Path(__file__).parent

def load(p):return json.loads(Path(p).read_text())
def verify(d,locked):
    plan=load(d/"PLAN.json");rows=load(d/"ROWS.json");s=load(d/"SUMMARY.json")
    confirm=plan["namespace"]=="confirm";caseplan=IDLE_CASES if plan["mode"]=="idle" else QUERY_CASES
    if not confirm and len(rows)==1:caseplan=caseplan[:1]
    checks={"summary_hashes":s["plan_sha256"]==filehash(d/"PLAN.json") and s["rows_sha256"]==filehash(d/"ROWS.json"),
            "source_hashes_match":all(filehash(HERE/n)==h for n,h in plan["source_hashes"].items()),
            "cases_match_fixed_plan":[r["family"] for r in rows]==[f for f,_,_ in caseplan],
            "confirm_commitment_matches":not confirm or plan["seed_commitment"]==(ROOT/"prereg/blind_seed_g35.sha256").read_text().strip(),
            "model_sha_locked":not confirm or (bool(locked) and plan["model_sha256"] in locked)}
    arm_totals={};case_results=[];all_raw=[]
    for i,r in enumerate(rows):
        expected=arms_for(plan["mode"],i)
        casecheck={"arms":r["arms"]==expected,"row_status":r["status"]=="PASS","common":all(r.get("common_checks",{}).values()),
                   "arm_results":set(r.get("outputs",{}))==set(expected),"each_arm_checks":set(r.get("checks",{}))==set(expected) and all(all(k.values()) for k in r["checks"].values())}
        raw=[]
        for arm,config in expected.items():
            path=d/f"raw-{i:02d}-{arm}.json"
            if not path.exists():casecheck["raw_"+arm]=False;continue
            x=load(path);raw.append(x);all_raw.append(x)
            casecheck["raw_"+arm]=(x["model_sha256"]==plan["model_sha256"] and x["protocol"]==["boot","sealed","state","state_ready","query","result"]
                                  and x["sealed"]["checkpoint_sha256"]==r["original_state_sha"]
                                  and x["sealed"]["restored_wall_ns"]<=r["question_start_wall_ns"]
                                  and x["sealed"]["state_bytes"]<=plan["persistent_budget"] and x["result"]["active_upper_bytes"]<=plan["active_declared_budget"])
            o=r.get("outputs",{}).get(arm)
            if o is not None:
                a=arm_totals.setdefault(arm,{"correct":0,"scored":0})
                a["correct"]+=int(o["correct"]);a["scored"]+=1
        case_results.append({"family":r["family"],"checks":casecheck,"boundary_pass":all(casecheck.values()),
              "query_arms":{k:{"correct":v["correct"],"predicted":v["predicted"],"query_changed_ticks":v["query_changed_ticks"],
                              "idle_changed_state":v["idle_changed_state"]} for k,v in r.get("outputs",{}).items()}})
    checks["case_rows_all_verified"]=len(case_results)==len(caseplan) and all(r["boundary_pass"] for r in case_results)
    return {"directory":str(d),"namespace":plan["namespace"],"mode":plan["mode"],"model_sha256":plan["model_sha256"],
            "checks":checks,"boundary_status":"PASS" if all(checks.values()) else "PARTIAL" if any(x["boundary_pass"] for x in case_results) else "FAIL",
            "case_results":case_results,"arm_totals":arm_totals,"actual_readouts":len(all_raw),"cpu_seconds":s["cpu_seconds_total"],"wall_seconds":s["wall_seconds"],
            "max_worker_peak_rss_kib":s["peak_child_rss_kib"],"conservative_worker_peak_sum_kib":max((sum(o["peak_rss_kib"] for o in r.get("outputs",{}).values()) for r in rows),default=0),
            "max_declared_retained_bytes":s["declared_active_upper_max"],"max_persistent_state_bytes":s["max_persistent_bytes"],
            "median_worker_model_compute_ms":s["median_worker_model_compute_ms"],"summary_sha256":filehash(d/"SUMMARY.json")}
def main():
    p=argparse.ArgumentParser();p.add_argument("dirs",nargs="+",type=Path);p.add_argument("--model-sha",action="append",default=[]);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();rows=[verify(d,set(a.model_sha)) for d in a.dirs]
    res={"scope":"sealed representative exact candidate checks; G3/4/5 capability gate requires independent main evaluation",
         "number_of_model_runs":len(rows),"boundary_pass_runs":sum(r["boundary_status"]=="PASS" for r in rows),
         "readouts":sum(r["actual_readouts"] for r in rows),"cpu_seconds_total":sum(r["cpu_seconds"] for r in rows),
         "sum_wall_seconds":sum(r["wall_seconds"] for r in rows),"models":rows}
    a.out.write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2));return int(res["number_of_model_runs"]!=res["boundary_pass_runs"])
if __name__=="__main__":raise SystemExit(main())
