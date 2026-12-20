"""Offline verification of the released synthetic records, without executing any recorded action."""
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.dont_write_bytecode = True
from pisces_h01 import attention
from sandbox.baseline import TREE, UPSTREAM
from experiments.design import generate, plan
from pisces_h01.codec import hashed

EV = BASE/"evidence"
M = EV/"mechanisms"


def require(test, label):
    if not test:
        raise ValueError(label)


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines()]


def manifest():
    entries = {}
    for line in (EV/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(re.fullmatch("[a-f0-9]{64}", digest) and name not in entries, "manifest entry")
        entries[name] = digest
    paths = {str(f.relative_to(EV)): f for f in EV.rglob("*")
             if f.is_file() and f != EV/"SHA256SUMS"}
    require(entries.keys() == paths.keys(), "missing or surplus evidence")
    for name, f in paths.items():
        require(f.resolve() == f and hashlib.sha256(f.read_bytes()).hexdigest() == entries[name], name)
    for f in [BASE/"README.md", *(BASE/"docs").glob("*.md")]:
        for link in re.findall(r"\[[^\]]+\]\(([^)#]+)", f.read_text()):
            if "://" not in link:
                p = (f.parent/link).resolve()
                require(p.is_relative_to(BASE.parents[1]) and p.exists(), f"{f.name} {link}")
    matrix = (BASE/"docs/tracking.md").read_text()
    for prefix in [f"PS-{i:02}" for i in range(1, 29)]+["H01-"+i for i in "ABCDEFG"]:
        require(matrix.count("| "+prefix+" ") == 1, prefix)
    results = (M/"results.txt").read_text()
    for i in range(1, 13):
        require(any(f"T{i:02}" in line and line.endswith("... ok")
                    for line in results.splitlines()), f"missing T{i:02}")
    require("\nOK\n" in results and "ERROR" not in results and "FAIL" not in results, "extension suite")
    print("Digests, documentation links and full requirement index verified.")


def regressions():
    fixed = load(M/"t01-fixed.json")
    require(fixed["upstream"] == UPSTREAM and fixed["baseline_tree"] == TREE, "H00 provenance")
    a,b = fixed["original"],fixed["disabled"]
    for field in ("model","types","calls","wakes","decision","steps"):
        require(a[field] == b[field], f"T01 {field}")
    require(a["types"]["message"] == 2 and a["calls"]["responder"] == 1, "T01 reply")
    files = sorted((EV/"native").glob("ubuntu-*.json"))
    hashes = set()
    for p in files:
        r = load(p)
        hashes.add(r["sha"])
        require(len({t["name"] for t in r["tests"]}) == r["passed"] == 122
                and all(t["outcome"] == "ok" for t in r["tests"]) and not r["rc"], p.name)
    require({UPSTREAM,a["sha"]} <= hashes and len(hashes) >= 3, "missing original or H01")
    for p in (EV/"native").glob("cloud-*.json"):
        d = load(p)
        require(len(d["tests"]) == d["passed"]+d["failed"] == 122, p.name)
        require(sorted(t["name"] for t in d["tests"] if t["outcome"]=="FAIL")
                == sorted(d["failed_scripts"]) and bool(d["failed"]) == bool(d["rc"]), p.name)
    print("T01 matched disabled/original. Native test inventories reconciled, including failures.")


def projections():
    cases = {}
    for p in sorted((EV/"audits").glob("T*.json")):
        d = load(p)
        require(d["stored"] == d["rebuilt"] and d["test"] == "test_"+p.stem, p.name)
        cases[p.stem] = d["projection"]
    def case(key):
        record, = (r for name,r in cases.items() if name.startswith(key))
        return record
    require(len(case("T02_kill")["events"]) == 4, "T02 crash")
    require(set(e["kind"] for e in case("T03_account")["entities"]) ==
            {"message","account","person_hypothesis"}, "T03 referents")
    require({"unknown","supported","contested","refuted"} <=
            {s["became"] for r in cases.values() for s in r.get("revisions",[])}, "four states")
    require(any(s["incomplete"] for s in case("T04_bounded")["revisions"]), "T04 incomplete")
    require(any(s["reason"] == "event_predates_registration" and s["brier"] is None
                for s in case("T05_T06")["outcomes"]), "T05 late disclosure")
    require({"expired_unobserved","contradicted","verified"} <=
            {s["status"] for s in case("T06_coverage")["outcomes"]}, "T06 late outcomes")
    require({"actual","simulation"} == {b["mode"] for b in case("T07_real")["lineage"]}, "T07 branches")
    require(case("T09_actual")["outcomes"][0]["status"] == "verified", "T09 resource observation")
    require(case("T10_withdrawal")["active_scoped"] == [{"active":0}], "T10 denied")
    print("T02–T07, T09 and T10 verified against paired live/replay summaries.")


def verify_block(request, report):
    require(request["run"] == report["native_run"], "wrong provider run")
    text = request["messages"][0]["content"]
    match, = attention.PATTERN.finditer(text)
    (_, block), = attention.blocks(text)
    require(json.loads(match.group(1)) == report["rendered"], "actual provider block")
    sel = report["selection"]
    require(report["input"] in text and attention.sha(block) == sel["block_hash"]
            and sel["run"] == report["native_run"] and sel["prompt"] == report["prompt"], "T08 rendering")
    require(attention.tokens(block) <= 1200 and len(report["rendered"]["candidates"]) <= 6, "bound")
    return sel


def mechanism():
    main, expected, ablated, off = (load(M/f"t08-517-{arm}.json")
                                     for arm in ("error","expected","no_error","disabled"))
    require(len({r["input"] for r in (main,expected,ablated,off)}) == 1, "input changed")
    for r in (expected,ablated,off):
        require("type=idle" in r["decision"] and "action" not in r["types"]
                and not r.get("next_observation"), "control arm")
    require(ablated["outcome"]["brier"] == main["outcome"]["brier"] == .81
            and expected["outcome"]["brier"] == .01 and off["selection"] is None, "control scores")
    req = load(M/"t08-provider-request.json")
    sel = verify_block(req, main)
    events = {s["step_id"]:s for s in main["chain"]}
    ids = [row["id"] for row in main["index"]]
    require(len(ids)==len(set(ids)) and len(ids) == sum(main["types"].values()), "T08 log")
    order = [main["prior_prediction"],main["measurement"],main["outcome"]["id"],
             main["new_belief_revision"],sel["id"],main["native_run"],main["prompt"],
             main["next_prediction"],sel["receipt"],main["next_observation"]]
    positions = [ids.index(k) for k in order]
    require(positions == sorted(positions), "T08 temporal order")
    require(events[main["prior_prediction"]]["payload"]["probabilities"] == [.9,.1]
            and main["outcome"]["evidence"] == [main["measurement"]], "T08 prior and reading")
    item, = (x for x in main["rendered"]["candidates"] if x["kind"] == "prediction_error")
    require(str(uuid.UUID(item["data"]["prediction"])) == main["prior_prediction"], "T08 attribution")
    require(sel["id"] in events[main["next_prediction"]]["causal_refs"]
            and main["next_prediction"] in events[main["next_observation"]]["causal_refs"],
            "T08 causal references")
    require(item["data"]["readings"][0]["value"] == main["next_reading"]["object"]
            and main["next_reading"]["detail"]["sha256"] == hashlib.sha256(b"output").hexdigest(),
            "T08 actual follow-up")
    require(main["decision"] == req["answer"] and 'pisces-h01 world query' in req["answer"]
            and 'pisces-h01 predict register' in req["answer"] and '"status":"supported"' in main["stdout"]
            and not main["shell_exit"] and main["types"]["action"] == 1, "T08 tools")
    later, = [e["payload"] for e in events.values() if e["kind"]=="h01.prediction.resolved"
              and e["payload"]["prediction"] == main["next_prediction"]]
    require(later["status"]=="verified" and later["evidence"]==[main["next_observation"]], "T08 later")
    two = load(M/"t08-911-error.json")
    nxt = load(M/"t08-911-followup-request.json")
    verify_block(nxt, two)
    require(len(two["executions"])==2 and two["stdout"].strip() in nxt["messages"][-1]["content"]
            and "predict register" not in two["decision"] and "predict register" in nxt["answer"]
            and all(q["exit"]==0 for q in two["executions"]), "T08 shell feedback")
    normal,low = load(M/"t09-pressure.json")
    require(len(normal["context"]["candidates"])>len(low["context"]["candidates"])==1, "T09 pressure")
    busy = load(M/"t11-busy.json")
    require(busy["replies"]==1 and busy["reply_to"]==busy["incoming"]
            and busy["runs_before_derived"]==busy["runs_after_derived"] and not busy["extra_wakes"],"T11")
    limits = load(M/"t12-boundary.json")
    require(not any(limits[key] for key in ("delivery","messages","shell_exit","error_steps"))
            and limits["result"]=="confined", "T12")
    print("T08–T12 actual block, action, second reading, controls, resource and isolation records verified.")


def models():
    for path in ("provider-check.json","provider-terra.json"):
        d = load(EV/path)
        r = d["result"]
        require(r["turns"]==r["budget_reservations"]==1 and not r["simulated"] and r["ok"]
                and r["ledger_matches"] and not r["sent_chat"] and not d["exit_code"], path)
    d = load(EV/"provider-terra-trial.json")
    require(not d["ok"] and d["exit"] and d["result"] is None and d["provider_turns"] <= d["calls_limit"],
            "failed live trial must remain a failure")
    for key,v in d["reported_usage"].items():
        require(sum(x["usage"][key] for x in d["requests"])==v, "provider receipts")
    for x in load(M/"sealed-lab.json")["runs"]:
        require(x["replay"] and x["ok"] and x["stopped"] and not x["extra_timer_requests"],"sealed")
    one,two = load(EV/"model/checkpoints.json")["runs"]
    require(one["result"]["root"] == two["result"]["root"]
            and one["result"]["steps"] == two["result"]["prior_steps"],"continuity")
    for x in (one,two,load(EV/"model/overlap.json")["outcome"]):
        r=x["result"]
        require(x["simulated"] and not x["provider_turns"] and not r["sent_external"]
                and r["ledger_matches"] and r["replay_matches"] and r["stopped"] and r["paused"], "offline")
    print("Limited probes, failed real session and simulated sessions accounted for separately.")


def pilots():
    d=EV/"experiments"
    m=load(d/"manifest.json")
    s=load(d/"summary.json")
    trials=lines(d/"pilotDrain.jsonl")
    indices=lines(d/"steps.jsonl")
    require(m["mode"]=="offline" and s["behavior_experiment"]=="not_run", "experiment scope")
    require(len(trials)==len(indices)==s["attempted"]==s["planned"]==len(m["trials"]), "trial count")
    for design,spec,record,steps in zip(plan(),m["trials"],trials,indices,strict=True):
        world=generate(spec["case"],spec["seed"],spec["history"])
        require(dict(design,world_hash=hashed(world))==spec and spec["tag"]==record["tag"]==steps["tag"],
                "unmatched environment")
        require(record["events"]==len(steps["rows"]) and steps["rows"][0][0]==record["root"],"trial index")
        require(record["calls"]<=m["calls"], "hard cap")
        if record["ok"]:
            require(not record["exit"] and record["executions"] and not any(record["executions"]),"execution")
            if spec["arm"]=="A":
                require(not any(row[1].startswith("h01") for row in steps["rows"]), "H00 contamination")
            else:
                require(record["replay"] and record["prompts"]==record["receipts"], "trial receipts")
    require(sum(t["ok"] for t in trials)==s["completed"], "completed")
    print(f"Matched offline trials {s['completed']}/{len(trials)}. Real B01–B05 not run.")


def fixed_comparison():
    from statistics import median
    root=EV/"fixed"
    stats=load(root/"totals.json")
    design=load(root/"manifest.json")
    run=load(root/"summary.json")
    records=lines(root/"trials.jsonl")
    steps=lines(root/"steps.jsonl")
    require(design["trials"]==load(EV/"experiments/manifest.json")["trials"]
            and design["h00"]==UPSTREAM and design["h00_tree"]==TREE
            and design["h01"]==load(EV/"extended/gatesMonitor.json")["release"]
            and design["model"]=="offline-h01" and design["mode"]==stats["mode"]=="offline"
            and run["behavior_experiment"]=="not_run", "protocol or world mismatch")
    require(run["planned"]==run["attempted"]==len(records)==len(steps)==len(design["trials"])==175,
            "fixed budget design")
    require(not stats["rc"] and run["completed"]==175 and not run["failures"]
            and len(run["paired_costs"])==140 and len(run["paired_histories"])==25
            and all(x["changed"] is None for x in run["paired_histories"]),"offline scope")
    for item in ("manifest","summary"):
        require(hashlib.sha256((root/(item+".json")).read_bytes()).hexdigest()==stats[item+"_sha256"],
                "batch hashes")
    by_tag={}
    worlds={}
    for t,r,index in zip(design["trials"],records,steps,strict=True):
        tag=t["tag"]
        require(tag==r["tag"]==index["tag"] and tag not in by_tag,"one record per arm")
        by_tag[tag]=r
        worlds.setdefault(tag[:-1],set()).add(t["world_hash"])
        counts=index["rows"]
        require(counts[0][0]==r["root"] and len(counts)==r["events"] and r["ok"] and not r["exit"]
                and 0<r["calls"]<=design["calls"] and r["prompt_bytes"]>0
                and all(v is None for v in r["expenses"].values())
                and r["executions"] and not any(r["executions"]) and not r["errors"]
                and re.fullmatch(r"[a-f0-9]{64}",r["source_sha256"]), "fixed trial")
        types=[s[1] for s in counts]
        require("delivery" not in types and types.count("prompt")==r["prompts"]
                and types.count("shell-output")==len(r["executions"]),"actual events")
        if t["arm"]=="A":
            require(not any(k.startswith("h01") for k in types) and not r["receipts"], "original")
        else:
            require(r["replay"] and r["prompts"]==r["receipts"],"treatment")
    require(len(worlds)==35 and all(len(x)==1 for x in worlds.values()), "unmatched environment")
    paired={(item["original"],item["treatment"]):item for item in run["paired_costs"]}
    for tag,r in by_tag.items():
        if tag.endswith("A"):
            continue
        control=tag[:-1]+"A"
        require(paired[(control,tag)]["calls_delta"]==r["calls"]-by_tag[control]["calls"],
                "matched calls")
        require((r["calls"],by_tag[control]["calls"])==(2,3) if tag.startswith("B03") else
                r["calls"]==by_tag[control]["calls"], "short-window comparison")
    def totals(rows,summary):
        for k in ("calls","events","recorded_actions","errors","prompts","receipts","extra_wakes","prompt_bytes"):
            require(summary[k]==sum(x[k] for x in rows),"total "+k)
        for k in ("wall_s","cpu_s"):
            require(summary[k]==round(sum(x[k] for x in rows),3),"total "+k)
        require(len(rows)==summary["n"]==summary["complete"]
                and sum(len(x["executions"]) for x in rows)==summary["executions"]
                and median(x["wall_s"] for x in rows)==summary["median_wall_s"]
                and not summary["failed_exec"],"aggregate")
    totals(records,stats["combined"])
    for arm in "ABCDE":
        totals([x for x in records if x["tag"][-1]==arm],stats["by_arm"][arm])
    for case in ("B01","B02","B03","B04","B05"):
        totals([x for x in records if x["tag"].startswith(case)],stats["by_case"][case])
    print("Fixed H01 cadence. 175 offline trials, 140 matched costs, and 25 B05 history pairs verified.")


def cadence():
    d = EV/"cadence"
    output = (d/"results.txt").read_text()
    require("Ran 75 tests" in output and "\nOK\n" in output and "FAIL" not in output
            and "ERROR" not in output and output.count("... ok") == 75
            and "test_T09_fixed_native_idle_deadlines" in output, "cadence suite")
    timers = load(d/"t09-fixed-cadence.json")
    require(timers["wakes"] == ["reactive/observation:lab"] + ["spontaneous/timer"]*3
            and timers["idle_steps"] == 4 and timers["extra_wakes"] == 0, "timer sequence")
    targets = [a["target"] for a in timers["samples"]]
    require(targets == sorted(set(targets)) and len(targets) == 3, "missing timer")
    for a in timers["samples"]:
        require(a["target"]-int(a["written"]) == a["delay"] in (4, 5)
                and a["level"] == 1 and a["ticks"] == 0, "fixed native deadline")
    sealed = load(d/"sealed.json")
    check = sealed["session"]
    r = check["result"]
    require(not sealed["exit"] and len(sealed["tests"]) == 7
            and all(a["ok"] and a["replay"] and a["stopped"] and a["provider"] == "offline-h01"
                    for a in sealed["tests"]), "sealed timers")
    require(not check["exit"] and check["simulated"] and check["ok"] and not check["provider_turns"]
            and r["paused"] and r["stopped"] and r["ledger_matches"] and r["replay_matches"]
            and not r["sent_external"] and not any(r["shell_exits"]), "session timers")
    m, s = load(d/"manifest.json"), load(d/"summary.json")
    trials = load(d/"trials.json")
    require(m["h01"] == sealed["release"] and s["behavior_experiment"] == "not_run"
            and s["planned"] == s["completed"] == s["attempted"] == len(trials) == 10
            and not s["failures"], "new B03 scope")
    require({(a["arm"],a["history"]) for a in trials} == {(k,h) for k in "ABCDE" for h in (0,1)},
            "B03 treatment groups")
    for spec, a in zip(m["trials"], trials, strict=True):
        require(spec["tag"] == a["tag"] and a["world_hash"] == spec["world_hash"]
                == hashed(generate("B03",13,a["history"])) and a["ok"] and a["mode"] == "offline"
                and not a["behavior_evidence"] and a["calls"] <= m["calls"]
                and not a["exit"] and not any(x["rc"] for x in a["executions"]), "B03 records")
        if a["arm"] == "A":
            require(a["replay"] is None and not any(k.startswith("h01") for k in a["event_types"]),
                    "B03 baseline")
        else:
            require(a["replay"] and a["extra_wakes"] == 0, "B03 H01 replay")
    print("Fixed H01 timer verified. Three native waits, sealed controls and ten offline B03 trials.")


def private_sessions():
    folder = EV/"night"
    prior = (folder/"qr-revision-failure.txt").read_text()
    require("native_error" in prior and "FAILED (failures=1)" in prior, "lost original failure")
    for record, total in (("reader-suite", 87), ("continuity", 7), ("continuation-suite", 88),
                          ("terminal-and-review", 9)):
        output = (folder/(record+".txt")).read_text()
        require(f"Ran {total} tests" in output and "\nOK\n" in output
                and all(term not in output for term in ("ERROR", "FAIL", "skipped")),
                "private test records")
    stress = load(folder/"overlap.json")
    original = stress["instrumented_control"]
    require(not original["ok"] and not original["provider_turns"] and original["simulated"]
            and original["controller"]["masked"] == original["controller"]["gate_refusal"] == 1,
            "refusal control")
    require(len(stress["unmodified_repeats"]) == 6 and len(stress["after"]) == 10, "stress scope")
    for q in stress["unmodified_repeats"] + stress["after"]:
        require(q["simulated"] and q["overlap"] and q["ok"] and q["rc"] == q["provider_turns"] == 0
                and q["drained"] and q["ledger_matches"] and q["replay_matches"]
                and q["paused"] and q["stopped"] and not q["sent_external"]
                and q["local_replies"] == 1 and not any(q["shell_exits"]), "overlap")
        require([i["hint"] for i in q["inputs"]].count("responder") == 1
                and sorted(i["index"] for i in q["inputs"]) == list(range(q["calls"]))
                and all(sum(i["usage"][k] for i in q["inputs"]) == q["usage"][k]
                        for k in ("in_tok", "out_tok")), "overlap accounting")
    trial = load(folder/"ubuntu.json")
    old, day, check = trial["interval"], trial["dialog"], trial["reconciled"]
    require(trial["verified"] and trial["offline"] and trial["prior_ledger_preserved"]
            and trial["blocked_after_stop"] and not old["running"] and not day["sent_external"]
            and old["completed"] == old["planned"] == 1 and old["submitted"] == old["failed"] == 0
            and old["reserved"] == check["metered"] and old["web_reads"] == check["web_snapshots"] == 3
            and check["dialogs"] == 1 and check["dialog_calls"] == day["calls"] <= 6
            and day["decision"] == "replied" and day["ledger_matches"] and day["replay_matches"]
            and day["stopped"] and day["paused"] and day["drained"] and not any(day["shell_exits"])
            and not old["native_totals"]["message"] and not old["native_totals"]["delivery"],
            "operator controlled continuation")
    local = load(folder/"local-example.json")
    require(local["verified"] and local["offline"] and not local["interval"]["submitted"]
            and not local["public_controls"] and local["interval"]["web_reads"] == 0
            and local["blocked_after_stop"], "offline example")
    batch = load(folder/"science.json")
    trial = batch["example"]
    require(batch["exit"] == 0 and trial["offline"] and trial["public_controls"]
            and trial["blocked_after_stop"] and trial["verified"]
            and trial["interval"]["web_reads"] == trial["reconciled"]["web_snapshots"] ==
            len(batch["source_counts"]) == 4 and 1 <= batch["source_counts"]["science"] <= 3
            and not trial["interval"]["submitted"] and trial["reconciled"]["dialogs"] == 1
            and trial["reconciled"]["metered"] == 2 and trial["reconciled"]["note_files"] == 1
            and trial["dialog"]["ledger_matches"] and not trial["dialog"]["sent_external"],
            "public reading list")
    login = load(folder/"login.json")
    failed = login["prior_profile_probe"]
    require(not login["scan_attempted"] and failed["exit"] == 2 and not failed["diagnostic"]["private_mount"]
            and failed["retest"]["private_mount"] and all(failed["retest"].values())
            and {o["operation"] for o in login["outputs"]} == {"--check", "--check-profile"}
            and all(o["exit"] == 0 and o["pinned"] and o["peer_count"] == 1 and o["screen"] == "scannable"
                    and not any(o[k] for k in ("account_verified", "active", "delivery", "model_started"))
                    for o in login["outputs"]), "login checks")
    print("Offline interval, manual continuation, stop, actual prompts and delayed reply accounting verified.")
    print("Fixed web sources and isolated login screen tested. No personal session or messaging evidence.")



def native_prompt_for(path, evidence, sha):
    request = load(path)
    require(request["run"]==evidence["run"], "provider run")
    text = request["messages"][0]["content"]
    match, = attention.PATTERN.finditer(text)
    (_, block), = attention.blocks(text)
    require(json.loads(match.group(1))==evidence["rendered"]
            and attention.sha(block)==sha, "provider request")
    return request


def followups():
    folder=EV/"extended"
    low, normal, limited, off = records = load(folder/"t09-resource-chain.json")
    require([r["arm"] for r in records]==["low","normal","no_background","disabled"],
            "resource arms")
    for r in records:
        observed=r["first"]
        require(r["replay_matches"] and r["cap"]==3 and r["exit"]==0 and
                observed["evidence"]==[r["measured"]] and observed["status"]=="contradicted"
                and observed["brier"]==.81, "independent call")
    for r in low,normal:
        candidates=r["rendered"]["candidates"]
        soma,=(i["data"] for i in candidates if i["kind"]=="soma")
        require(not soma["simulated"] and soma["calls_remaining"]==2
                and soma["pressure"]==r["arm"] and r["second"]["status"]=="verified"
                and r["second"]["brier"]==.0784
                and r["second_reading"]==dict(sensor="adapter.reservations",value=1), "resource follow-up")
    require(len(low["rendered"]["candidates"])==1 and low["choice"]=="defer"
            and normal["choice"]=="attempt" and "episode query" in normal["action"]
            and limited["choice"]==off["choice"]=="idle" and not off["rendered"]
            and all("second" not in o for o in (limited,off)), "resource controls")
    request=native_prompt_for(folder/"t09-resource-request.json",normal,normal["block_sha"])
    require(request["answer"]==normal["action"],"resource action")
    explicit, hypothesis, no_bg, no_error = group = load(folder/"t10-relation-chain.json")
    require([r["arm"] for r in group]==["explicit","hypothesis","no_background","no_error"]
            and len({(r["signal"],r["seed"],r["text"],r["account"],r["old"],r["new"]) for r in group})==1,
            "attribution controls")
    for r in group:
        require(not r["delivery"] and r["replay_matches"] and r["revoked"]
                and len(set(r["utterances"]+r["attestations"]))==4
                and r["outcome"]["evidence"]==[r["measurement"]]
                and r["outcome"]["status"]=="contradicted" and r["outcome"]["brier"]==.81
                and r["exits"]==[0]*len(r["commands"]) and r["withdrawn"]!=r["current"], "attribution")
        candidates=r["rendered"]["candidates"]
        referents=[x for x in candidates if x["kind"]=="relation"]
        if r["arm"]=="no_background":
            require(not referents,"no relation")
        else:
            rel,=referents
            require(str(uuid.UUID(rel["target"]))==r["current"] and rel["data"]["account"]==r["account"]
                    and rel["data"]["source"]==r["source"] and rel["data"]["value"]==r["new"]
                    and not rel["data"]["grants_permission"],"relation attribution")
        require(any(x["kind"]=="prediction_error" for x in candidates)==(r["arm"]!="no_error"),"error arm")
    require(hypothesis["source"]=="hypothesis" and explicit["source"]=="explicit_statement"
            and all(len(r["commands"])==1 and "type=idle" in r["commands"][0]
                    and "outcome2" not in r for r in group[1:]),"attribution ablation")
    request=native_prompt_for(folder/"t10-relation-request-1.json",explicit,explicit["block_hash"])
    second=load(folder/"t10-relation-request-2.json")
    require(second["run"]==request["run"] and explicit["commands"]==[request["answer"],second["answer"]]
            and "relation query" in request["answer"] and "predict register" in second["answer"]
            and explicit["readback"] in second["messages"][-1]["content"]
            and json.loads(explicit["readback"])==dict(contact=0,external_delivery=False,
                shared_episodes=[explicit["episode"]],active=[dict(id=explicit["current"],value=explicit["new"])])
            and explicit["outcome2"]["status"]=="verified" and explicit["outcome2"]["brier"]==.0625
            and explicit["reading"]["exists"] and explicit["reading"]["sha256"]==
            hashlib.sha256(b"field report").hexdigest(),"attribution and measurement")
    print("Resource and attribution changes reached the provider. Queries, controls and measurements matched.")


def long_duration():
    d=EV/"extended"
    summary=load(d/"comparison.json")
    a,b,c,f,g=summary["attempts"]
    require([a["exit"],b["exit"],c["exit"],f["exit"],g["exit"]]==[1,1,0,0,0]
            and a["checkout"]==b["checkout"] and a["last_ok"]["index"]==b["last_ok"]["index"]==34,
            "prior failures")
    prior=lines(d/"prior-failure.jsonl")
    require(prior[-1]["probe"]==35 and prior[-1]["hints"]==["recap","recap","monolith"]
            and prior[-1]["counts"]["error"] and not prior[-1]["complete"], "prior summary pressure")
    run=lines(d/"long-run.jsonl")
    receipt=summary["independent"]
    require(receipt["exit"]==0 and receipt["sha"]==g["checkout"] and receipt["end"]>receipt["start"]
            and len(run)==49 and run[-1]==g["summary"] and run[-1]["verified"]
            and g["program_sha256"]==f["program_sha256"], "long run")
    for path, meta in (("prior-failure.jsonl",b),("long-run.jsonl",g)):
        require(hashlib.sha256((d/path).read_bytes()).hexdigest()==meta["stdout_sha256"],"run digest")
    steps=rollups=0
    for i, record in enumerate(run[:-1],1):
        require(record["ok"] and record["index"]==i and record["steps"]>steps,"checkpoint")
        steps=record["steps"]
        if i<=44:
            rollups+=record["recap"]
            require(record["cumulative_rollups"]==rollups and record["recap"] in (0,1)
                    and record["calls"]==2+record["recap"] and record["scheduled_gap"]==(0 if i==1 else 900),
                    "bounded memory")
        else:
            require(record["dialog"] and 1<=record["calls"]<=6,"follow-on dialogue")
    s=run[-1]
    result=s["reconciled"]
    require(s["committed"]==44 and s["identity_limit"]==48 and s["offline"] and s["accelerated_wait"]
            and not s["web"] and s["submitted"]==0 and s["tiers"]==["t1","t2"]
            and s["old_history_unchanged"] and s["rejected_next"]
            and result["other_metered"]==s["rollups"]==rollups>0
            and result["run_metered"]==s["monolith"]==88
            and result["metered"]==s["simulated_turns"]==88+rollups<=132
            and result["dialogs"]==4 and result["dialog_calls"]==sum(s["dialog_calls"])
            and s["dialog_calls"]==[x["calls"] for x in run[44:-1]]
            and not s["native_counts"]["delivery"] and not result["bad_shell_exits"], "closed interval")
    print("Original tier collision retained. Limited interval, both tiers, later dialogs and refusal verified.")


def deployments():
    d=EV/"extended"
    for record,total in (("brief",6),("resource-suite",94),("session-controls",9),("login-suite",98),
                         ("full-suite",99)):
        data=(d/(record+".txt")).read_text()
        require(f"Ran {total} tests" in data and "\nOK\n" in data
                and sum(l.endswith("... ok") for l in data.splitlines())==total
                and all(term not in data for term in ("ERROR","FAIL","skipped")),record)
    for name in ("gatesUID","gatesProof","gatesMonitor"):
        q=load(d/(name+".json"))
        require(not q["leaks"] and q["shell_rc"]==q["leak_rc"]==0 and q["core"]["code"]<=12500,
                "source gates")
    record=load(d/"guest-uid.json")
    require(hashlib.sha256((BASE.parents[1]/record["file"]).read_bytes()).hexdigest()==record["sha256"],
            "stock test digest")
    earlier=record["history"][:-2]
    require(all(x["exit"] for x in earlier)
            and all(any("failed=6" in s for s in x["results"]) for x in earlier[-2:]), "PAM failure")
    for check in record["history"][-2:]:
        data=check["results"]
        require(not check["exit"] and "H01_VM guest_drop=ok" in data and "H01_VM_RC=0" in data
                and "53 passed, 0 failed" in data and sum("actually runs with shellm UID" in s for s in data)==4
                and sum("unreadable configuration" in s for s in data)==2, "guest UID")
    record=load(d/"screens.json")
    require([v["surface"] for v in record["gtk"]]==["signed_in_surface","login_required","offline_notice",
            "unverified_surface","unverified_surface"] and all(r["isolated"] and not r["identifiers"]
            and r["surface"]==r["expected"] for r in record["gtk"]), "GTK indicators")
    screen=record["check_profile"]
    require(record["desktop_lab_rc"]==record["check_profile_rc"]==0 and screen["screen"]=="scannable"
            and screen["surface"]=="login_required" and not screen["account_verified"]
            and not screen["delivery"] and not record["status"]["active"] and record["verify_rc"]==2
            and record["verify_when_stopped"]["category"]=="no_active_session","desktop preflight")
    print("Source checks, isolated UID change and private desktop controls verified without account data.")


def terminal():
    d=EV/"terminal"
    audit=load(d/"desktop.json")
    gates=load(d/"gatesPhone.json")
    q=audit["official_empty_profile"]
    require(audit["commit"]==gates["release"] and audit["exit"]==gates["shell_rc"]==gates["leak_rc"]==0
            and not gates["leaks"] and gates["core"]["code"]<=12500, "desktop source")
    require(q["pinned"] and q["peer_count"]==1 and q["screen"]=="scannable"
            and q["surface"]=="login_required" and not any(q[k] for k in
                ("delivery","model_started","account_verified","active")), "login boundary")
    require(len(audit["surfaces"])==5 and all(t["surface"]==t["expected"] and t["isolated"]
            and not t["identifiers"] for t in audit["surfaces"]), "desktop layout")
    require([(r["columns"],r["rows"],r["modules"]) for r in audit["terminal"]]
            ==[(80,24,37),(80,32,41)], "VTE reference geometry")
    for result in audit["terminal"]:
        require(result["application"]=="xfce4-terminal" and result["isolated"] and not result["real_login"]
                and min(result["width"],result["height"])>0 and result["cleared_before_exit"]
                and result["scannable"] and result["restored"],"display and clear")
    for name,count in (("controls",11),("suite",100),("suite-outcomes",102)):
        log=(d/(name+".txt")).read_text()
        require(f"Ran {count} tests" in log and "\nOK\n" in log and "test_T12_wait_for_phone" in log
                and sum(l.endswith("... ok") for l in log.splitlines())==count
                and not any(s in log for s in ("ERROR","FAIL","skipped")),name)
    print("Both isolated terminals decoded the synthetic pattern and cleared it before exit.")
    report=load(d/"wake-outcomes.json")
    r=report["history"]
    require(report["real_model"] is False and len(r)==5 and [x["index"] for x in r]==list(range(1,6)),
            "ordered history")
    expected=((0,0,1,0),(0,1,1,0),(1,1,1,0),(2,1,1,0),(2,1,1,1))
    keys=("recorded_wakes","explicit_idle_wakes","post_final_idle_wakes","unclassified_wakes")
    for pos,(row,totals) in enumerate(zip(r,expected,strict=True)):
        complete=pos<4
        require(tuple(row["cumulative"][k] for k in keys)==totals and not row["counts"]["delivery"]
                and row["state"]==("completed" if complete else "partial")
                and row["shell"]==([0] if complete else []),"outcome history")
    require(r[0]["counts"]["idle"]==r[1]["counts"]["idle"]==r[3]["counts"]["idle"]==1
            and r[2]["counts"]["observation"]==r[3]["counts"]["h01.request"]==1
            and not r[4]["counts"]["final"], "underlying activity")
    v=report["verified"]
    require(v["idle_other"]==2 and v["metered"]==4 and v["idle_within_run"]==1
            and tuple(v[k] for k in keys)==expected[-1],"receipt counts")
    doc=load(d/"gatesOutcomes.json")
    require(doc["shell_rc"]==doc["leak_rc"]==0 and doc["core"]["code"]<=12500 and not doc["leaks"],
            "review checks")
    run=(d/"choices.txt").read_text()
    require("Ran 5 tests" in run and "\nOK\n" in run and "FAIL" not in run,"review run")
    print("Explicit idle, post-final markers, observations, proposals and network interruptions distinguished.")


def reports():
    from pisces_h01 import snapshots
    from math import log
    d=EV/"reports"
    gates=load(d/"gatesReports.json")
    require(gates["shell_rc"]==gates["leak_rc"]==0 and gates["core"]["code"]<=12500
            and not gates["leaks"],"snapshot revision")
    test=(d/"snapshots.txt").read_text()
    require("Ran 9 tests" in test and "\nOK\n" in test and "FAIL" not in test,"snapshot tests")
    before=load(d/"digital-report.json")
    other=load(d/"digital-match.json")
    live=load(d/"live-public.json")
    require(gates["release"]==live["release"] and live["telemetry"]=="public_https"
            and before["telemetry"]==other["telemetry"]=="simulated","feed provenance")
    scored=load(d/"live-scored.json")
    for a in (before,other,live,scored):
        require(a["model"]=="offline" and a["real_calls"]==0 and len(a["pulses"])==3,"offline proof")
        data=a["observed"]
        require([i["edition"] for i in data]==[1,2,3],"order")
        pairs=0
        for first,second in zip(data,data[1:]):
            if a is live or a is scored:
                for edition in (first,second):
                    require([r["source"] for r in edition["sources"]]==["geomagnetic","seismic","weather"],
                            "numeric reports")
            for x,y in zip(first["sources"],second["sources"],strict=True):
                require(x["source"]==y["source"] and x["fetched_ms"]<y["fetched_ms"]
                        and x["digest"]!=y["digest"],"fresh reads")
                changed=x["content_hash"]!=y["content_hash"]
                require(changed==(a is other and first["edition"]==1),"content vs timestamp")
                expected="changed" if changed else "same"
                require(snapshots.comparison(first,second,x["source"])["status"]==expected,"comparison")
                pairs+=1
        check=a["independent"]
        require(check["web_snapshots"]==sum(len(e["sources"]) for e in data)
                and check["web_comparisons"]==pairs and not check["bad_shell_exits"]
                and check["shell_blocks"]==len(a["responses"])==check["metered"],"reconciliation")
        for idx,w in enumerate(a["pulses"],1):
            require(w["checkpoint"]==idx and w["state"]=="completed" and not any(w["shell_exits"])
                    and w["reserved"]==sum(r["edition"]==idx for r in a["responses"])
                    and not w["counts"]["delivery"] and not w["counts"]["error"],"pulse")
        choices=[ans["choice"] for ans in a["responses"]]
        mismatch=a is not other
        require(choices==(["forecast","compare","forecast_after_comparison","idle"] if mismatch
                          else ["forecast","idle","idle"])
                and ("prediction_error" in a["responses"][1]["candidates"])==mismatch,"feedback")
    require([(r["status"],r["actual"],r["brier"]) for r in other["adjudications"]]==
            [("verified","changed",.01)],"control outcome")
    offers=before["offers"]
    for i,rec in enumerate(offers):
        require(rec["producer"]=="operator" and rec["mode"]=="actual"
                and rec["payload"]["edition"]==i+1
                and rec["payload"]["sources"]==before["observed"][i]["sources"],"offer")
    require(len(offers)==3 and len(before["adjudications"])==2,"three editions and two predictions")
    for i,(pred,obs,result) in enumerate(zip(before["forecasts"],before["observations"],
                                             before["adjudications"],strict=True)):
        source,value,at,instance=next(snapshots.transitions(offers[i],offers[i+1]))
        p=pred["payload"]
        detail=obs["payload"]["detail"]
        prob=p["probabilities"]
        require(obs["causal_refs"]==[o["step_id"] for o in offers[i:i+2]] and obs["producer"]=="observer"
                and obs["mode"]==pred["mode"]=="actual" and pred["producer"]=="model"
                and obs["payload"]["covered"] and source==obs["payload"]["object"]==p["target"]["object"]
                and detail==dict(topic=snapshots.TOPIC,value=value,instance=instance),"report evidence")
        require(result["commitment"]==hashed(p) and pred["step_id"]==result["prediction"]
                and [obs["step_id"]]==result["evidence"] and pred["observed_at"]<p["start"]<=at<=p["deadline"]
                and at==obs["occurred_at"]==result["sample_at"]<=obs["observed_at"],"prospective")
        require(p["outcomes"]==["changed","same"] and value==result["actual"]=="same"
                and result["status"]==["contradicted","verified"][i]
                and result["brier"]==round(prob[0]**2,12)==[.81,.04][i]
                and result["surprise"]==round(-log(prob[1]),12),"independent scoring")
    print("Nine public readings, six digital comparisons and synthetic scoring controls verified.")
    gates=load(d/"gatesScore.json")
    require(gates["shell_rc"]==gates["leak_rc"]==0 and gates["core"]["code"]<=12500
            and not gates["leaks"] and gates["release"]==scored["release"]
            and scored["telemetry"]=="public_https","score revision")
    for record,count in (("suite-reports",105),("suite-score",105),("score-checks",8)):
        log=(d/(record+".txt")).read_text()
        require(f"Ran {count} tests" in log and "\nOK\n" in log and "test_T05_T06_T08_T11_real_web" in log
                and sum(l.endswith("... ok") for l in log.splitlines())==count
                and not any(s in log for s in ("ERROR","FAIL","skipped")),record)
    votes=scored["independent"]
    require(votes["report_registered"]==votes["recorded_wakes"]==2
            and votes["report_contradicted"]==votes["report_verified"]==votes["explicit_idle_wakes"]==1
            and not votes["report_unscored"] and votes["stdout_wakes"]==3 and not votes["stderr_wakes"]
            and votes["report_mean_brier_micro"]==round(1e6*(.9**2+.2**2)/2),"real data, offline policy")
    require(scored["observed"][0]["sources"][0]["fetched_ms"]>
            live["observed"][-1]["sources"][0]["fetched_ms"],"separate public runs")
    print("Nine more HTTPS readings. Independent offline score and public report controls verified.")


def long_reports():
    d=EV/"reports"
    result=lines(d/"interval.jsonl")
    last=result[-1]
    metrics=last["reconciled"]
    meta=load(d/"interval-control.json")
    gates=load(d/"gatesStress.json")
    require(gates["shell_rc"]==gates["leak_rc"]==0 and gates["core"]["code"]<=12500
            and not gates["leaks"] and gates["release"]==meta["revision"]
            and meta["end"]>meta["start"] and meta["rc"]==0
            and meta["telemetry"]==last["telemetry"]=="simulated"
            and hashlib.sha256((d/"interval.jsonl").read_bytes()).hexdigest()==meta["record_sha256"],
            "interval controls")
    require(len(result)==49 and last["verified"] and last["committed"]==44
            and last["identity_limit"]==48 and last["offline"] and last["accelerated_wait"]
            and not last["web"] and not last["submitted"] and last["tiers"]==["t1","t2"]
            and last["old_history_unchanged"] and last["rejected_next"]
            and not last["native_counts"]["delivery"], "sealed history")
    prev=set()
    steps=samples=pairs=differences=seals=0
    for i,rec in enumerate(result[:-1],1):
        require(rec["index"]==i and rec["ok"] and rec["steps"]>steps,"checkpoint index")
        steps=rec["steps"]
        if i>44:
            require(rec["dialog"] and 1<=rec["calls"]==last["dialog_calls"][i-45]<=6,"manual receipt")
            continue
        present={"geomagnetic","seismic","weather","science"}
        if i%7==0:
            present.remove("geomagnetic")
        if i%5==0:
            present.remove("science")
        if i%11==0:
            present.clear()
        expected=len(present & prev)
        require(rec["telemetry"]=="simulated" and len(present)==rec["sources"]
                and rec["pairs"]==expected and rec["changed"]==(0 if i%3 else expected)
                and rec["scheduled_gap"]==(0 if i==1 else 900) and rec["recap"] in (0,1)
                and rec["calls"]==2+rec["recap"],"evidence when both samples exist")
        samples+=rec["sources"]
        pairs+=rec["pairs"]
        differences+=rec["changed"]
        seals+=rec["recap"]
        require(rec["cumulative_rollups"]==seals,"seals")
        prev=present
    require(samples==metrics["web_snapshots"]==146 and pairs==metrics["web_comparisons"]==118
            and differences==39 and metrics["report_registered"]==0 and metrics["report_mean_brier_micro"] is None
            and metrics["dialogs"]==4 and sum(last["dialog_calls"])==metrics["dialog_calls"]
            and metrics["run_metered"]==last["monolith"]==88 and metrics["other_metered"]==last["rollups"]==seals
            and metrics["metered"]==last["simulated_turns"]==88+seals<=132 and not metrics["bad_shell_exits"]
            and metrics["recorded_wakes"]==44 and metrics["note_files"]==1, "long report review")
    print("All 44 synthetic publication steps, 4 dialogs, gaps, both tiers, and checkpoint cap verified.")


def isolated_profiles():
    d=EV/"desktop"
    gates=load(d/"gatesMount.json")
    data=load(d/"isolated.json")
    require(data==load(d/"initial.json"),"independent profile run")
    require(gates["shell_rc"]==gates["leak_rc"]==0 and gates["core"]["code"]<=12500 and not gates["leaks"]
            and gates["release"]==data["release"] and data["isolated"] and len(data["checks"])==2,"profile revision")
    for result,expected in zip(data["checks"],(("--check","temporary",None),
                                               ("--check-profile","single_fresh_bind","login_required")),strict=True):
        require((result["check"],result["scope"],result["surface"])==expected and not result["rc"]
                and result["screen"]=="scannable" and not any(result[k] for k in (
                    "active","delivery","account_verified","model_started")),"isolated desktop")
    for name,count in (("unit",11),("suite",106)):
        log=(d/(name+".txt")).read_text()
        require(f"Ran {count} tests" in log and "\nOK\n" in log and "test_T12_no_competing_login" in log
                and sum(l.endswith("... ok") for l in log.splitlines())==count
                and not any(s in log for s in ("ERROR","FAIL","skipped")),name)
    print("Both official empty login surfaces isolated from older profiles. No personal login tested.")


def recovery_reports():
    d=EV/"recovery"
    gate=load(d/"gatesRecover.json")
    require(gate["shell_rc"]==gate["leak_rc"]==0 and gate["core"]["code"]<=12500 and not gate["leaks"]
            and gate["release"]=="c58b396f1aded1e853758f4022de406e6fa54a43","recovery gates")
    record,adopted=(d/"dual.txt").read_text().splitlines()
    result=json.loads(record)
    require(result["legacy"]=="2e9965bc05c24793cf6a18f1cc248f8e26979913"
            and result["legacy_tree"]=="a694f812f1467c2e9a2ceced571f92775d373dc5"
            and result["separate_interpreter"] and result["originals_unchanged"] and result["verified"]
            and result["submitted"]==0 and result["offline_provider_errors"]==6
            and result["failed_indices"]==[5,6] and result["started"]==12 and result["completed"]==10
            and result["attempts"]==28 and result["independent_dialog"] and result["dialog_calls"]==5
            and re.fullmatch(r"Reaped [0-9]+ adopted children",adopted),
            "old interpreter followed by two independent resumptions")
    for path,count,method in ((d/"targeted.txt",6,"test_T02_T09_T11_T12_no_reuse"),
                              (d/"upgrade.txt",1,"test_recovery_upgrade.Recovery"),
                              (d/"brief.txt",4,"test_T02_T09_T11_T12_no_reuse"),
                              (d/"suite.txt",107,"test_T02_T09_T11_T12_no_reuse"),
                              (EV/"reports/suite-score.txt",105,"test_snapshot.")):
        log=path.read_text()
        require(f"Ran {count} test" in log and "\nOK\n" in log and method in log
                and sum(l.endswith("... ok") for l in log.splitlines())==count
                and not any(s in log for s in ("ERROR","FAIL","skipped")),str(path.name))
    print("Recovery, interrupted requests, summaries and two sequential offline outages reconciled.")


def archive(path):
    """Match the attached synthetic archive to the committed index. Extract nothing."""
    from collections import Counter
    from io import BytesIO
    from zipfile import ZipFile
    from pisces_h01.adapter import plain_file
    old = EV/"experiments"
    fixed = EV/"fixed"
    sources = [(old, load(old/"batches.json")[-1]["offline_archive"], "pilotDrain.jsonl"),
               (fixed, load(fixed/"totals.json"), "trials.jsonl")]
    # Verify the bounded original bytes before parsing the ZIP directory.
    with plain_file(path) as file:
        data = file.read(max(s["bytes"] for _,s,_ in sources)+1)
    digest = hashlib.sha256(data).hexdigest()
    matched = [(d,table) for d,s,table in sources if s["sha256"] == digest and s["bytes"] == len(data)]
    require(len(matched)==1, "archive length or SHA-256 differs from both released batches")
    directory,table = matched[0]
    plan = load(directory/"manifest.json")
    records,steps = lines(directory/table),lines(directory/"steps.jsonl")
    with ZipFile(BytesIO(data)) as package:
        members = {"manifest.json", "summary.json"} | {q["tag"]+".json" for q in plan["trials"]}
        require(len(package.namelist()) == len(members) == 177 and set(package.namelist()) == members
                and all(a.file_size <= 2**20 for a in package.infolist()), "archive roster")
        for form in ("manifest.json", "summary.json"):
            require(package.read(form)==(directory/form).read_bytes(), "protocol or result mismatch")
        for spec,record,index in zip(plan["trials"],records,steps,strict=True):
            tag = spec["tag"]
            raw = package.read(tag+".json")
            require(hashlib.sha256(raw).hexdigest()==record["source_sha256"],"trial digest")
            r = json.loads(raw)
            require(all(r[k]==spec[k] for k in ("tag","case","seed","history","arm","world_hash"))
                    and r["mode"]=="offline" and r["model"]==plan["model"] and not r["behavior_evidence"]
                    and r["ok"] and not r["failures"] and not r["exit"] and not r["api_invoice_usd"],
                    "trial parameters")
            keys=("id","type","ts","run","refs")
            # The compact index keeps the detailed kind of extension events.
            # The native histogram only sees their common type. A proposal
            # remains a native h01.request until accepted.
            def native(label):
                return "h01" if label.startswith("h01.") and label!="h01.request" else label
            require(index==dict(tag=tag,rows=[[x[k] for k in keys] for x in r["index"]])
                    and r["event_types"]==dict(Counter(native(x["type"]) for x in r["index"])), "event stream")
            require([(x["id"],x["run"]) for x in r["executions"]]
                    ==[(x["id"],x["run"]) for x in r["index"] if x["type"]=="shell-output"],
                    "execution links")
            count = len(r["calls"])
            require([c["n"] for c in r["calls"]]==list(range(1,count+1))
                    and count==r["budget"]["calls_used"]<=plan["calls"]==r["budget"]["calls_limit"]
                    and count+r["budget"]["calls_remaining"]==plan["calls"], "reservations")
            h=r["h01"] or {}
            expected=dict(tag=tag,root=r["root"],source_sha256=hashlib.sha256(raw).hexdigest(),
                          ok=True,exit=0,calls=count,expenses=r["usage"],events=len(r["index"]),
                          recorded_actions=r["recorded_actions"],errors=r["event_types"].get("error",0),
                          executions=[x["rc"] for x in r["executions"]],prompts=r["event_types"].get("prompt",0),
                          receipts=sum(bool(q["receipt"]) for q in h.get("selections",[])),
                          extra_wakes=h.get("extra_wake_requests",0),replay=h.get("replay_equivalent"),
                          wall_s=r["observer_elapsed"],cpu_s=r["cpu_seconds"])
            if directory==fixed:
                expected["prompt_bytes"]=sum(c["prompt_bytes"] for c in r["calls"])
            require(record==expected, "trial totals")
    return directory.name


def cognition():
    """Recompute the study from synthetic wire fields, not from the narrative."""
    import runpy
    audit = runpy.run_path(str(BASE/"experiments/check-prompt-study"))
    totals = audit["audit"]()
    require(totals==load(EV/"cognition/measures.json"),"comparison")
    votes = audit["review"](totals)
    for folder in (EV/"cognition", EV/"cognition/unicode"):
        require(len(audit["check_window"](folder))==4 and len(audit["check_inline"](folder))==4,"render")
    ops = load(EV/"cognition/operator-check.json")
    real = ops["trials_cli"]
    require(real["code"]==4 and real["outcome"]=="PARTIAL" and real["submissions"]==totals["all"]["calls"]
            and real["usage_known"]==totals["all"]["measured"] and real["cost_currency"] is None
            and real["wall_seconds"]<=real["maximum_seconds"],"trial limits")
    for arm,side in totals["totals"].items():
        marks = votes[arm]["counts"]
        require(marks["accepted"]==side["accepted"] and
                marks["reused_detail"]<=marks["continued"]<=marks["accepted_feedback"]<=side["feedback"],
                "denominators")
    check = ops["suites"][-1]
    require(check["commit"]==ops["v_current"] and check["exit"]==0 and
            len(check["tests"])==check["run"]==check["passed"] and set(check["tests"].values())=={"ok"},
            "runtime tests")
    require(all(g["loc"]<=g["limit"]==12500 and not any(g["codes"].values()) and
                not g["whitespace_errors"] for g in ops["core_gates"]), "runtime gates")
    require([r["exit"] for r in ops["suites"] if r["passed"]!=r["run"]]==[1],
            "earlier failure disclosed")
    stream = ops["slow"]["output"]
    require(ops["slow"]["exit"]==0 and stream["simulated"] and stream["worker_seconds"]==[300]*2
            and stream["rtt"][0]>=394 and stream["progress"][0]==5 and stream["ledger"]
            and stream["replay"] and stream["ending"]=="voluntary_final" and not stream["sent_external"],
            "idle vs time")
    stop = ops["projection_stop"]["output"]
    require(ops["projection_stop"]["exit"]==0 and stop["deadline_preserved"] and stop["original_files_unchanged"]
            and stop["discarded"]+stop["sealed_calls"]==stop["final_reserved"]<=180
            and stop["real_calls"]==0 and not stop["sent_external"] and stop["after_stop_seconds"]>=300,
            "continuation")
    require(ops["before"]["issue"]["controller"]["category"]=="missing_receipt"
            and ops["after"]["complete"]==1 and ops["after"]["requested"] and
            all(r["reference"] and r["book_present"] and r["estimate"]<=600
                for r in ops["after"]["requested"]),"source under pressure")
    gaps=ops["inline"]
    require(gaps["synthetic"] and not gaps["external"] and gaps["run_count"]==1
            and gaps["after_each_call"]==[[False,False],[True,False],[False,True]]
            and gaps["replay_verified"] and all(e["presented"] for e in gaps["exchanges"])
            and [e["decision"] for e in gaps["exchanges"]]==["no-reply","simulated"],
            "one run interleave")
    reader=ops["reader"]
    require(reader["verified"]==totals["all"]["calls"]+8 and reader["net_requests"]==reader["js_errors"]==0
            and reader["archive"],"reader")
    viewer=load(EV/"observation/checks.json")
    require(viewer["reader_release"]==ops["v_current"] and viewer["browser"]["revoked"]
            and viewer["browser"]["redactions"] and viewer["browser"]["denied"]
            and not any(viewer[k]["exit"] for k in ("browser","host_self_test","tests","js")),
            "optional view")
    print("Verified 25 paired synthetic-history requests to Terra, 8 offline examples, known usage, "
          "interruption, same-run DM handling and monitor checks. Five arms incomplete.")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description="Check published synthetic evidence without replaying commands.")
    parser.add_argument("--archive", type=Path, action="append", default=[],
                        help="Also verify a released offline trial ZIP. Repeat for both batches.")
    options=parser.parse_args()
    for check in (manifest,regressions,projections,mechanism,models,pilots,fixed_comparison,cadence,private_sessions,
                  followups,long_duration,deployments,terminal,reports,long_reports,isolated_profiles,recovery_reports,cognition):
        check()
    for path in options.archive:
        print(f"Verified the {archive(path)} archive against all 175 event and cost indices.")
