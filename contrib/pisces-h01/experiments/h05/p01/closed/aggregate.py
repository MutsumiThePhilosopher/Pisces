"""Aggregate private-confirmation output commitments after evaluator completes, no seed access."""
from pathlib import Path
import hashlib,json,statistics
ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    freeze=read(ROOT/"prereg/numpy_B5_freeze.json")
    results={"scope":"Scoped actual OS sealed B5 sample; full G1/G2 in independent main evaluator; PS06/08 etc not automatically attained","freeze_sha256":sha(ROOT/"prereg/numpy_B5_freeze.json"),
             "expected_training_seeds":[r["seed"] for r in freeze["candidates"]],"candidate_results":[],"advanced_diagnostics":[],"missing":[]}
    actual_rows=[];pairs=[]
    commitment=(ROOT/"prereg/blind_seed.sha256").read_text().strip()
    for c in freeze["candidates"]:
        seed=c["seed"];tag=f"s{seed}";d=ROOT/"results"/f"sealed-g12-{tag}";pair=ROOT/"results"/f"sealed-pair-{tag}"
        if not d.is_dir():results["missing"].append(d.name)
        else:
            plan=read(d/"PLAN.json");rows=read(d/"rows.json");s=read(d/"SUMMARY.json")
            checks={"seed_commitment_match":plan["seed_commitment"]==commitment,"source_hashes_match":all(sha(HERE/n)==h for n,h in plan["harness_source_hashes"].items()),
                    "model_sha_locked":plan["model_sha256"]==c["sha256"] and all(r.get("model_sha256")==c["sha256"] for r in rows),
                    "conditions_locked":[r["family"] for r in rows]==["F01","F02","F03","F04"],
                    "correct_scope":plan["plan"]=="g12" and plan["namespace"]=="confirm" and plan["fixed_query_ticks"]==freeze["query_K"],
                    "all_boundary_pass":len(rows)==4 and all(r["status"]=="PASS" and all(r["checks"].values()) for r in rows),
                    "rows_and_plan_hash_match":s["plan_sha256"]==sha(d/"PLAN.json") and s["rows_sha256"]==sha(d/"rows.json"),
                    "state_cap":all(r.get("state_bytes")==freeze["state_bytes"] for r in rows)}
            raw=[read(p) for p in sorted(d.glob("raw-*.json"))]
            checks["raw_model_and_protocol"]=len(raw)==4 and all(r["model_sha256"]==c["sha256"] and r["protocol"]==["boot","sealed","state","state_ready","query","result"] for r in raw)
            results["candidate_results"].append({"training_seed":seed,"checks":checks,"boundary_pass":all(checks.values()),
                        "accuracy_count":sum(bool(r.get("correct")) for r in rows),"cases":len(rows),"summary_sha":sha(d/"SUMMARY.json")})
            actual_rows.extend(rows)
        if not pair.is_dir():results["missing"].append(pair.name)
        else:
            ps=read(pair/"SUMMARY.json")
            if ps.get("status")=="PASS":
                rows=[read(p) for p in sorted(pair.glob("raw-*.json"))]
                ps["candidate_hash_correct"]=ps["model_sha256"]==c["sha256"] and len(rows)==2 and all(r["model_sha256"]==c["sha256"] for r in rows) and ps["seed_commitment"]==commitment and all(sha(HERE/n)==h for n,h in ps["source_hashes"].items())
                ps["training_seed"]=seed;ps["summary_sha"]=sha(pair/"SUMMARY.json")
            pairs.append(ps)
        dd=ROOT/"results"/f"sealed-B5-advanced-diagnostic-{tag}"
        if dd.is_dir():
            dx=read(dd/"SUMMARY.json");results["advanced_diagnostics"].append({"training_seed":seed,"status":dx["status"],"cases":dx["cases"],"correct":dx["correct"]})
    good=[r for r in actual_rows if r.get("status")=="PASS"]
    results.update(status="PASS" if not results["missing"] and all(r["boundary_pass"] for r in results["candidate_results"]) and len(pairs)==3 and all(p.get("status")=="PASS" and p["candidate_hash_correct"] for p in pairs) else "PARTIAL",
                   confirmed_boundary_count=len(good),confirmed_cases=len(actual_rows),confirmed_correct=sum(bool(r.get("correct")) for r in actual_rows),
                   paired_cases=len(pairs),paired_boundary_count=sum(p.get("status")=="PASS" and p.get("candidate_hash_correct",False) for p in pairs),
                   paired_both_correct=sum(bool(p.get("both_correct")) for p in pairs),paired_changed_class=sum(bool(p.get("changed_class")) for p in pairs),
                   state_bytes=sorted(set(r["state_bytes"] for r in good)),checkpoint_wire_bytes=sorted(set(r["checkpoint_wire_bytes"] for r in good)),
                   active_declared_upper_max=max((r["conservative_active_upper_bytes"] for r in good),default=None),
                   peak_child_rss_kib=max((r["peak_rss_kib"] for r in good),default=None),
                   median_model_compute_ms=statistics.median(r["model_compute_ms"] for r in good) if good else None,
                   median_wall_s=statistics.median(r["wall_s"] for r in good) if good else None)
    (HERE/"AGGREGATE.json").write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
    return int(results["status"]!="PASS")
if __name__=="__main__":raise SystemExit(main())
