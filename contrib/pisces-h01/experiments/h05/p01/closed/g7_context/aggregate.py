"""Audit all three independent representative artifacts without accessing blind seed."""
import hashlib,json,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2]
expected={
617:"2de1f9f8292d736137f830163f41dcf2993ce1b1485ddbfe81529610d9d1ca74",
641:"5c843964e321fa5e21b5d7b25b55594eac1e6bb9f0444a92875c2b40b785cfa6",
689:"809cb5d8d972290d9a1d1d47573a00da5345f769c7a014d4a71ff7041677a648"}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
all_rows=[];audits=[];by_strata={}
for seed,mh in expected.items():
    d=R/"results"/f"sealed-g7-context-s{seed}"
    if not (d/"SUMMARY.json").is_file():
        audits.append({"training_seed":seed,"status":"NOT_RUN"});continue
    plan=json.loads((d/"PLAN.json").read_text()); summary=json.loads((d/"SUMMARY.json").read_text())
    rows=json.loads((d/"ROWS.json").read_text())
    check={"summary_digests":digest(d/"PLAN.json")==summary["plan_sha256"] and digest(d/"ROWS.json")==summary["rows_sha256"],
           "source_hashes":all(digest(R/p)==v for p,v in plan["source_hashes"].items()),
           "model_hash":plan["model_sha256"]==summary["model_sha256"]==mh==digest(R/"p01/results/context_correction"/f"fast_{seed}"/"weights.npz"),
           "confirm":plan["namespace"]=="confirm" and plan["seed_commitment"]==(R/"prereg/blind_seed_custom_g7_repair.sha256").read_text().strip(),
           "all_cases":len(rows)==5 and {(x.get("case"),x.get("stratum")) for x in rows}=={("association","old"),("association","new_seen"),("affine","old"),("affine","new_seen"),("affine","new_unseen")},
           "raw_model_hash":True,"exact_native_logits":True,"boundary":summary["status"]=="PASS"}
    for x in rows:
        if "prediction" not in x:
            check["boundary"]=False;continue
        raw=json.loads((d/f"raw-{x['case']}-{x['stratum']}.json").read_text())
        check["raw_model_hash"]&=raw["model_sha256"]==x["model_sha256"]==mh
        check["exact_native_logits"]&=raw["result"]["logits"]==x["logits"]==x["native_logits"]
        check["boundary"]&=all(x["checks"].values())
        k=x["case"]+"/"+x["stratum"];by_strata.setdefault(k,[]).append(x["correct"])
        all_rows.append(x)
    audits.append({"training_seed":seed,"checks":check,"status":"PASS" if all(check.values()) else "FAIL","summary":summary})
report={"scope":"independent sealed custom G7 representatives, no statistical gate or unseen affine inference claim",
        "status":"PASS" if len(audits)==3 and all(x["status"]=="PASS" for x in audits) else "PARTIAL" if all(x["status"]!="FAIL" for x in audits) else "FAIL",
        "audit":audits,"readouts":len(all_rows),"correct":sum(x["correct"] for x in all_rows),
        "strata":{k:{"correct":sum(v),"n":len(v)} for k,v in by_strata.items()},
        "persistent_bytes":max((x["state_bytes"] for x in all_rows),default=None),
        "retained_active_upper_bytes":max((x["active_upper_bytes"] for x in all_rows),default=None),
        "peak_worker_rss_kib":max((x["peak_rss_kib"] for x in all_rows),default=None),
        "trusted_bootstrap_native_read_coverage":"PARTIAL","official_CMM_Plastic_CTM":"NOT_RUN"}
print(json.dumps(report,indent=2))
