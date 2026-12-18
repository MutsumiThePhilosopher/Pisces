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
    block = text[match.start()-len(attention.INTRO)-1:match.end()]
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


if __name__=="__main__":
    for check in (manifest,regressions,projections,mechanism,models,pilots,cadence,private_sessions):
        check()
