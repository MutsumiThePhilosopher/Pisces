"""Read-only, finite reconciliation of grant receipts against the native logs.

Never load a provider, restore a HOME, open a note, evaluate a command, or
return raw trajectory rows. Only the networkless, unprivileged reader opens
the log and the native usage ledger. No signing material is needed.
"""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import subprocess

from pisces_h01 import adapter, attention, library
from pisces_h01.codec import (canonical, fields, number, parse, require, uid)
from . import interval, report_review, sealed, vault
from .wake import ACTIVITY


def checked_file(path, maximum=vault.MAX_BYTES):
    require(path==path.resolve(strict=True),"link")
    with adapter.plain_file(path) as f:
        data=f.read(maximum+1)
    require(len(data)<=maximum,"bounds")
    return data


def entry(steps, kind):
    found=[step for step in steps if step.get("type")=="h01" and step["kind"]=="h01."+kind]
    require(len(found)==1,"receipt_count")
    return found[0]


def check_prompt(steps, index, root, prior, *, dialog=False):
    offer=entry(steps,"library.offered")
    selected=[s for s in steps if s.get("kind")=="h01.attention.selected" and s["type"]=="h01"]
    presented=[s for s in steps if s.get("kind")=="h01.attention.presented" and s["type"]=="h01"]
    require(offer["payload"].get("dialog",False) is dialog and len(selected)==len(presented)
            and 1<=len(selected)<=(6 if dialog else 1), "selection_count")
    refs={s["step_id"] for s in selected}
    require(len(refs)==len(selected) and {r["payload"]["selection"] for r in presented}==refs,
            "presentation_pairs")
    candidates=0
    for selection in selected:
        receipt=next(r for r in presented if r["payload"]["selection"]==selection["step_id"])
        candidates+=check_presentation(steps, index, root, prior, offer, selection, receipt)
    return offer, candidates


def check_presentation(steps, index, root, prior, offer, selection, receipt):
    require(all(r["identity_id"]==r["branch_id"]==root and r["mode"]=="actual"
                for r in (offer,selection,receipt)), "identity")
    p, s, r = offer["payload"], selection["payload"], receipt["payload"]
    require(p["edition"]==index and p["first"] is (index==1)
            and (prior is None or (prior["step_id"] in offer["causal_refs"]
                and prior["payload"]["draft"]==p["draft"])), "continuity")
    require(s["library_ref"]==offer["step_id"] and s["draft_opening"] is (index==1)
            and r["selection"]==selection["step_id"] and r["block_hash"]==s["block_hash"],
            "linkage")
    prompts=[k for k in steps if k["type"]=="prompt" and k["step_id"]==r["prompt"]
             and k.get("run_id")==r["run"]]
    require(len(prompts)==1,"prompt")
    body=prompts[0]["content"]
    prefix=len(attention.INTRO)+1
    matches=[m for m in attention.PATTERN.finditer(body) if m.start()>=prefix
             and attention.sha(body[m.start()-prefix:m.end()])==s["block_hash"]]
    require(len(matches)==1,"unmatched_context")
    rendered=parse(matches[0][1],32768)
    library=rendered["library"]
    require(library["ref"]==offer["step_id"] and library["edition"]==index
            and library.get("book")==p.get("book")
            and library.get("public_reads")==p.get("public_reads")
            and ("untrusted_opening" in library) is (index==1), "different_edition")
    return len(rendered["candidates"])


WAKE_CHOICES=("recorded_wakes","explicit_idle_wakes","post_final_idle_wakes","unclassified_wakes")


def wake_choice(steps, state):
    """Classify a completed single Monolith step by *event order*, never intent.

    A tool can write a file without emitting a work step. A FINAL can contain
    prose. Neither is sufficient to call a stock post-final marker a decision.
    No untrusted text, file contents, command or model reasoning is inspected.
    """
    unknown="unclassified_wakes"
    if state!="completed":
        return unknown
    headers=[(i,r.get("step_id")) for i,r in enumerate(steps) if r["type"]=="shellm-run"]
    if len(headers)!=1 or not headers[0][1]:
        return unknown
    first,run=headers[0]
    def positions(*kinds, monolith=False):
        return [i for i,r in enumerate(steps) if r["type"] in kinds and r.get("run_id")==run
                and (not monolith or r.get("source")=="monolith")]
    blocks=positions("shell-output")
    finals=positions("final")
    if len(finals)!=1 or not blocks or not first<blocks[0]<=blocks[-1]<finals[0]:
        return unknown
    # In the isolated append path only the supervisor binds the run id.
    # Proposals have their own enclosing run reference, not a content match.
    work=positions("thought","action","observation",monolith=True)
    idle=positions("idle",monolith=True)
    requests=[i for i,r in enumerate(steps) if r["type"]=="h01.request"
              and run in (r.get("refs") or ())]
    if any(first<i<blocks[-1] for i in work+requests):
        return "recorded_wakes"
    if any(r["type"] in ("thought","action","observation","h01.request") for r in steps):
        return unknown
    if len(idle)!=1 or sum(r["type"]=="idle" for r in steps)!=1:
        return unknown
    if first<idle[0]<blocks[-1]:
        return "explicit_idle_wakes"
    if idle[0]>finals[0]:
        return "post_final_idle_wakes"
    return unknown


def activity(steps, identity, totals):
    """Count observable effects without inspecting a command, reply or file contents."""
    # The stock Monolith can append a fallback idle *after* its final. An
    # idle already present before that block returns is a separate signal.
    finished=set()
    for s in reversed(steps):
        run=s.get("run_id")
        if s["type"]=="shell-output" and run:
            finished.add(run)
        if s["type"]=="idle":
            totals["idle_within_run" if run in finished else "idle_other"]+=1
    work=identity/"workdir"
    require(work==work.resolve(strict=True) and work.is_dir(), "work_location")
    sizes=[]
    with os.scandir(work) as entries:
        for item in entries:
            if library.NOTE.fullmatch(item.name) and item.is_file(follow_symlinks=False):
                sizes.append(item.stat(follow_symlinks=False).st_size)
    # This is a point-in-time directory count, not the number of write
    # calls, a document-access claim, or a measure of cognitive activity.
    totals["note_files"]=len(sizes)
    totals["note_bytes"]=sum(sizes)


def check_comparisons(steps, prior, current):
    """Only signed offer descriptors, times and observer links are needed, never the source text."""
    from pisces_h01 import snapshots
    expected=list(snapshots.transitions(prior,current))
    actual=[]
    for step in steps:
        if step["type"]!="h01" or step.get("kind")!="h01.observation.recorded":
            continue
        p=step["payload"]
        if p["matcher"]!="event/v1" or p["detail"].get("topic")!=snapshots.TOPIC:
            continue
        require(step["producer"]=="observer" and step["mode"]=="actual" and p["covered"] is True
                and step["identity_id"]==step["branch_id"]==current["identity_id"] and prior
                and step["causal_refs"]==[prior["step_id"],current["step_id"]]
                and step["occurred_at"]<=step["observed_at"],"report_origin")
        actual.append((p["object"],p["detail"]["value"],step["occurred_at"],p["detail"]["instance"]))
    require(actual==expected,"report_comparison")
    return len(actual)


def reconcile(folder, pulses):
    require(os.geteuid()>0, "unprivileged_reader")
    require(1<=len(pulses)<=vault.WAKE_CHECKPOINTS, "checkpoints")
    previous,prev_usage,previous_offer,root=b"",b"",None,None
    night,day=Counter(),Counter()
    reports=[]
    for i,rec in enumerate(pulses,1):
        dialog=rec["state"]=="dialog"
        require(rec["checkpoint"]==i and (dialog and i>1 or
                rec["state"] in ("partial","completed") and i<=interval.MAX_WAKES and not day),"sequence")
        totals=day if dialog else night
        identity=folder/f"v{i}"/"ids/pisces"
        info=checked_file(identity/"info.txt",16384).decode()
        rid=uid(dict(line.split("=",1) for line in info.splitlines())["root_trajectory"])
        require(root in (None,rid),"wrong_identity")
        root=rid
        log,_=adapter.find_log(identity/"trajectories",root)
        data=checked_file(log)
        require(data.startswith(previous) and len(data)>len(previous) and data.endswith(b"\n"),"log_prefix")
        steps=[parse(line,adapter.LINE_MAX) for line in data[len(previous):].splitlines()]
        previous=data
        if i==1:
            # Exclude stock identity bootstrap records from autonomous counts.
            steps=steps[steps.index(entry(steps,"library.offered")):]
        prior_offer,selected=check_prompt(steps,i,root,previous_offer,dialog=dialog)
        totals["web_comparisons"]+=check_comparisons(steps,previous_offer,prior_offer)
        previous_offer=prior_offer
        totals["candidates"]+=selected
        totals["steps"]+=len(steps)
        totals["web_snapshots"]+=len(prior_offer["payload"]["sources"])
        actual=Counter(s["type"] for s in steps)
        require(not actual["delivery"], "unexpected_delivery")
        if dialog:
            check_dialog(steps,actual,rec)
            day["dialogs"]+=1
        else:
            require(not actual["message"] and actual["shellm-run"]==1,"unexpected_chat")
            if rec["state"]=="completed":
                require(actual["final"]>0 and not actual["error"] and rec.get("unmetered",0)==0,
                        "incomplete_native_step")
            activity(steps,identity,totals)
            reports.extend(s for s in steps if s["type"]=="h01" and s["kind"] in (
                "h01.observation.recorded","h01.prediction.registered","h01.prediction.resolved"))
            outputs=[s for s in steps if s["type"]=="shell-output"]
            totals["stdout_wakes"]+=int(any(s.get("stdout") for s in outputs))
            totals["stderr_wakes"]+=int(any(s.get("stderr") for s in outputs))
            totals[wake_choice(steps,rec["state"])]+=1
            require(rec["counts"]=={k:actual[k] for k in ACTIVITY}
                    and rec["web_reads"]==len(prior_offer["payload"]["sources"]),"counts")
        codes=[s["exit"] for s in steps if s["type"]=="shell-output"]
        if rec["state"]=="completed":
            require(codes and codes[-1]==0,"failed_native_step")
        if "shell_exits" in rec:
            require(rec["shell_exits"]==codes, "shell_receipt")
        totals["bad_shell_exits"]+=sum(x!=0 for x in codes)
        totals["shell_blocks"]+=len(codes)
        ledger=identity/"usage/llm.jsonl"
        usage=checked_file(ledger) if os.path.lexists(ledger) else b""
        require(usage.startswith(prev_usage) and (not usage or usage.endswith(b"\n")), "ledger_prefix")
        rows=[parse(line,65536) for line in usage[len(prev_usage):].splitlines()]
        prev_usage=usage
        if "think_tok" in rec:
            require(number(rec["think_tok"],0,3*10**7,integer=True)==sum(
                    number(q["think_tok"],0,10**7,integer=True) for q in rows), "reasoning_usage")
        require(len(rows)+rec.get("unmetered",0)==rec["reserved"] and
                all(sum(q[k] for q in rows)==rec[k] for k in ("in_tok","out_tok")), "ledger")
        run_ids={s["step_id"] for s in steps if s["type"]=="shellm-run"}
        totals["run_metered"]+=sum(row.get("run_id") in run_ids for row in rows)
        totals["other_metered"]+=sum(row.get("run_id") not in run_ids for row in rows)
        totals["metered"]+=len(rows)
    counts={k:night[k] for k in METRICS}
    counts.update(report_review.scores(reports,root))
    counts["dialog_calls"]=day["metered"]
    counts["dialogs"]=day["dialogs"]
    return counts


METRICS=("steps","shell_blocks","bad_shell_exits","metered","web_snapshots","candidates","dialogs","dialog_calls",
         "idle_within_run","idle_other","note_files","note_bytes","run_metered","other_metered","web_comparisons",*WAKE_CHOICES,
         "stdout_wakes","stderr_wakes",*report_review.METRICS)


def inspect(slot, records, *, pending=None):
    # Committed generations are immutable. Never take the live writer's lock.
    # A new generation can race the check without changing the inspected prefix.
    root,_=vault.layout(slot)
    if pending is None:
        require(not os.path.lexists(root/"incomplete"),"pending")
    else:
        require(interval.read(root,"incomplete")==pending and pending["previous"]==len(records),
                "moving_guard")
    require(vault.generation(root/"checkpoints",vault.WAKE_CHECKPOINTS)==len(records),
            "moving_snapshot")
    cmd=["/usr/bin/bwrap",*(sealed.NS if not os.geteuid() else sealed.NAMESPACES),
         "--new-session","--die-with-parent","--hostname","h01-review",
         "--dir","/usr","--dir","/etc"]
    for name in ("bin","lib","lib64","share"):
        cmd+=["--ro-bind","/usr/"+name,"/usr/"+name]
    cmd+=["--symlink","usr/bin","/bin","--symlink","usr/lib","/lib",
          "--symlink","usr/lib64","/lib64","--ro-bind","/etc/alternatives","/etc/alternatives",
          "--dev","/dev","--proc","/proc","--ro-bind",str(sealed.ROOT),"/repo",
          "--ro-bind",str(root/"checkpoints"),"/snapshots","--chdir","/snapshots",
          "--",*(sealed.DROP if not os.geteuid() else []),"/usr/bin/python3","-IS",
          "/repo/contrib/pisces-h01/deploy/pisces-review","--reader"]
    p=subprocess.run(cmd,input=canonical(records).encode(),capture_output=True,timeout=85,
                     env=dict(PATH="/usr/bin:/bin",LANG="C.UTF-8",TZ="UTC"))
    require(p.returncode==0,"inspection_failed")
    metrics=fields(parse(p.stdout,1024),METRICS)
    for k in METRICS:
        if k=="report_mean_brier_micro":
            if metrics["report_verified"]==metrics["report_contradicted"]==0:
                require(metrics[k] is None,"empty_mean")
                continue
            number(metrics[k],0,10**6,integer=True)
        else:
            number(metrics[k],0,10**8,integer=True)
    require(metrics["report_registered"]==sum(metrics[k] for k in (
        "report_verified","report_contradicted","report_unscored")),"report_counts")
    return metrics


def interruption(event, previous, real):
    """The only interrupted controller eligible for operator review.

    The native usage prefix and completed shell count must not have advanced.
    A controller that produced new work, an unknown exit or a missing grant
    cannot be resumed through this path.
    """
    require(event["state"]=="failed" and event.get("failure")=="trial_failed"
            and not any(k in event for k in ("checkpoint","counts","ledger","in_tok","out_tok"))
            and event["submitted"]==(event["reserved"] if real else 0), "failed_record")
    c=event.get("controller",{})
    require(previous and c.get("phase")=="accounting" and c.get("category")=="ledger"
            and c.get("paused")==1 and c.get("reserved")==event["reserved"]
            and c.get("errors",0)>=1
            and c.get("presentations")==len(previous)+1
            and c.get("shell_blocks")==sum(x["counts"]["shell-output"] for x in previous)
            and c.get("ledger")==sum(x["reserved"]-x.get("unmetered",0) for x in previous),
            "unconfirmed_effects")


def recovered(folder, base, event, seq):
    """Verify immutable failure, transferred writer guard and operator decision."""
    from pisces_h01.codec import hashed
    i=event["index"]
    note=fields(interval.read(folder,f"continued-{i:02}.json"),
                ("index","failure_digest","guard_digest","authorized_at","next_slot","previous"))
    marker=fields(interval.read(base,f"interrupted-{i:02}"),("previous","attempted"))
    require(note["index"]==i and event["started"]<=marker["attempted"]<=event["ended"]
            and note["previous"]==marker["previous"]==seq and note["failure_digest"]==hashed(event)
            and note["guard_digest"]==hashed(marker)
            and event["ended"]<=note["authorized_at"]<note["next_slot"]
            and note["next_slot"]>=event["scheduled"]+interval.INTERVAL, "recovery_history")
    return note


def grant_integrity(folder, status, records):
    """Check individual reservations, including their order, even when totals agree."""
    plan=interval.slots(status["start"],status["until"])
    quota = status["model_calls"]
    require((quota==interval.MAX_CALLS or (quota==interval.PER_WAKE and len(plan)==1))
            and status["per_wake"]==interval.PER_WAKE
            and status["planned"]==len(plan) and type(status["real"]) is bool
            and type(status["allow_public"]) is bool and type(status.get("allow_science",False)) is bool
            and (not status.get("allow_science") or status["allow_public"]), "changed_limits")
    sources=(3+int(status.get("allow_science",False))) if status["allow_public"] else 0
    expected=set()
    last_end=status["start"]
    for x in records:
        i=x["index"]
        require(x["scheduled"] in plan and x["started"]<x["scheduled"]+interval.INTERVAL
                and last_end<=x["started"]<=x["ended"]<=status["until"]
                and x["started"]+interval.WINDOW<=status["until"],
                "window")
        last_end=x["ended"]
        n=number(x["reserved"],1,interval.PER_WAKE,integer=True)
        if "efforts" in x:
            require(quota==interval.PER_WAKE and type(x["efforts"]) is list
                    and 1<=len(x["efforts"])<=n and all(e in ("low","medium") for e in x["efforts"]),
                    "effort_levels")
        number(x["web_reads"],0,sources,integer=True)
        number(x.get("unmetered",0),0,int(x["state"]=="partial"),integer=True)
        if x["state"]!="failed":
            number(x["in_tok"],0,integer=True)
            number(x["out_tok"],0,integer=True)
        expected.update(f"turn-{i:02}-{j}" for j in range(1,n+1))
    require(expected=={p.name for p in folder.glob("turn-*")}
            and all(interval.private(folder/name).stat().st_size==0 for name in expected), "turn_records")


def review(slot, audit=False):
    base=vault._path(slot,False)
    folder=base.parent/(base.name+".interval")
    status=interval.state(folder)
    receipts=[interval.read(folder,f"pulse-{i:02}.json") for i in range(1,status["started"]+1)]
    require(len(receipts)<=status["planned"]<=interval.MAX_WAKES and 0<=status["reserved"]<=
            min(status["model_calls"],status["started"]*interval.PER_WAKE)
            and status["every"]==interval.INTERVAL, "limits")
    history=[]
    ready=[]
    failures=[]
    for i,x in enumerate(receipts,1):
        state=x["state"]
        require(x["index"]==i and state in ("completed","partial","failed","in_progress"),"index")
        require(status["start"]<=x["scheduled"]<=x["started"]<status["until"],"schedule")
        if i>1:
            require(x["scheduled"]-receipts[i-2]["scheduled"]>=interval.INTERVAL,"overlap")
        history.append(dict(index=i,utc=x["started"],elapsed=x.get("ended",x["started"])-x["started"],
                            state=state,reserved=x.get("reserved"),unmetered=x.get("unmetered",x.get("submitted",0) if state=="failed" else None)))
        if state=="failed":
            failures.append(x)
        if state in ("completed","partial"):
            require(all(x[k] is True for k in ("replay","ledger","paused","presented"))
                    and x["draft_opening"] is (i==1) and x["checkpoint"]==len(ready)+1
                    and x["submitted"]==(x["reserved"] if status["real"] else 0), "receipt")
            ready.append(x)
    result={k:status[k] for k in ("start","until","every","running","paused","stop_requested","real",
            "model_calls","planned","started","completed","failed","partial","checkpoints","submitted",
            "reserved","unmetered","in_tok","out_tok","native_totals","web_reads","external_messaging")}
    continued=sorted(folder.glob("continued-*.json"))
    marker="closed" if not continued else "closed-"+continued[-1].stem.split("-")[-1]
    result.update(history=history,first_excerpt_presented=bool(ready),
                  closed=(folder/marker).is_file() and not status["running"],
                  unsuccessful=len(failures),usage_cost=None,verified=False)
    if audit:
        require(ready and len(ready)+len(failures)==len(history)
                and len(failures)==len(continued)
                and sum(x["reserved"] for x in receipts)==status["reserved"],"incomplete_or_busy")
        grant_integrity(folder,status,receipts)
        for event in failures:
            prior=[x for x in ready if x["index"]<event["index"]]
            interruption(event,prior,status["real"])
            note=recovered(folder,base,event,len(prior))
            require(note["next_slot"] in interval.slots(status["start"],status["until"])
                    and all(x["scheduled"]>=note["next_slot"] for x in receipts[event["index"]:]),
                    "reused_window")
        more=continuations(base, status, result["closed"])
        result["reconciled"]=inspect(slot,ready+more)
        require(sum(result["reconciled"][k] for k in WAKE_CHOICES)==len(ready),"activity_counts")
        result["verified"]=True
    return result


def authorize_dialog(slot, live, seq):
    """No inheritance of an interval's consent. The caller must also hold the slot lock."""
    s=review(slot, True)
    require(s["closed"] and not s["running"] and not s["paused"] and not s["stop_requested"]
            and s["real"] is live and s["verified"] and s["completed"]>0
            and seq==s["checkpoints"]+s["reconciled"]["dialogs"], "dialog_not_authorized")


def commit_dialog(base, seq, live, report):
    r=report["result"]
    require(report["provider_turns"]==(r["calls"] if live else 0), "turns")
    # Keep manual grants distinct. Never overwrite an autonomous receipt and
    # never include message text, a user identifier or prompt in this file.
    item=dict(state="dialog", checkpoint=seq, real=live, reserved=r["calls"],
              submitted=report["provider_turns"], decision=r["decision"],
              presentations=r["presentations"], shell_exits=r["shell_exits"], **r["usage"])
    vault.write_private(base/f"dialog-{seq:02}.json",canonical(item).encode())
    vault.sync_dir(base)


def continuations(base, status, closed):
    paths=sorted(base.glob("dialog-*.json"))
    require(not paths or (closed and not status["running"] and len(paths)+status["checkpoints"]
                           <=vault.WAKE_CHECKPOINTS), "unclosed")
    entries=[]
    for i,path in enumerate(paths,status["checkpoints"]+1):
        require(path.name==f"dialog-{i:02}.json","unexpected_dialog")
        x=fields(interval.read(base,path.name),("state","checkpoint","real","reserved","submitted",
            "decision","presentations","shell_exits","in_tok","out_tok"))
        require(x["state"]=="dialog" and x["real"] is status["real"] and x["checkpoint"]==i
                and x["submitted"]==(x["reserved"] if status["real"] else 0)
                and x["decision"] in ("replied","no-reply"), "bad_dialog")
        number(x["reserved"],1,6,integer=True)
        number(x["presentations"],1,6,integer=True)
        entries.append(x)
    return entries


def check_dialog(steps,counts,rec):
    messages=[s for s in steps if s["type"]=="message"]
    require(len(messages)==1+int(rec["decision"]=="replied")
            and counts["shellm-run"]==rec["presentations"]==sum(
                s.get("kind")=="h01.attention.presented" for s in steps)
            and not counts["error"],"dialog_events")
    first=messages[0]
    require(first["from"]=="local-operator" and first["to"]=="pisces", "sender")
    decisions=[s["decision"] for s in steps if s["type"]=="observation"
               and s.get("trigger_step")==first["step_id"] and s.get("source")=="responder"
               and s.get("decision") in ("replied","no-reply","reply-failed")]
    require(decisions==[rec["decision"]], "responder")
    if len(messages)==2:
        out=messages[1]
        require(out["reply_to"]==first["step_id"] and out["from"]=="pisces"
                and out["to"]=="local-operator","unbound_reply")
