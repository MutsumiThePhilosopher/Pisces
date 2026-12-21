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
from pisces_h01.codex_rpc import RECORDED_EFFORTS
from pisces_h01.codec import (canonical, fields, number, parse, require, uid)
from . import archive_policy, compat_history, interval, report_review, sealed, vault
from .wake import ACTIVITY, boundary, check_boundary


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
    matches=[m for m, block in attention.blocks(body) if attention.sha(block)==s["block_hash"]]
    require(len(matches)==1,"unmatched_context")
    rendered=parse(matches[0][1],32768)
    library=rendered["library"]
    from pisces_h01.library import book_link, matches_listing
    if s.get("catalogue_only") is True:
        require("book" in p and "book" not in library and library.get("catalogue")==book_link(p["book"])
                and attention.tokens(attention.render(selection["step_id"],[],dict(
                    {k:v for k,v in library.items() if k!="catalogue"},book=p["book"])))>s["budget"],
                "invalid_book_link")
    else:
        require("catalogue_only" not in s and "catalogue" not in library and
                library.get("book")==p.get("book"),"different_edition")
    require(library["ref"]==offer["step_id"] and matches_listing(library,index,p)
            and library.get("session")==p.get("session")
            and library.get("slack")==p.get("slack")
            and library.get("public_reads")==p.get("public_reads")
            and ("untrusted_opening" in library) is (index==1), "different_edition")
    return len(rendered["candidates"])


WAKE_CHOICES=("recorded_wakes","explicit_idle_wakes","post_final_idle_wakes","unclassified_wakes")
FOLLOW_CHOICES=dict(zip(WAKE_CHOICES,("follow_recorded","follow_explicit_idle",
                                     "follow_post_final_idle","follow_unclassified")))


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


def check_reads(steps, offer, totals):
    """Count receipts, not web facts or claimed reading of a document."""
    from pisces_h01.public_read import failure, MAX_READS
    import re
    reads = number(offer["payload"].get("public_reads", 0), 0, MAX_READS, integer=True)
    totals["books"] += int("book" in offer["payload"])
    runs, requested, received = set(), set(), set()
    for s in steps:
        if s["type"] == "shellm-run":
            runs.add(s["step_id"])
        kind = s.get("kind")
        if s["type"] != "h01" or kind not in ("h01.web.requested", "h01.web.received"):
            continue
        p, refs = s["payload"], s["causal_refs"]
        require(s["mode"] == "actual" and s["identity_id"] == s["branch_id"] == offer["identity_id"]
                and re.fullmatch("[a-f0-9]{64}", p["digest"]), "public_scope")
        if kind == "h01.web.requested":
            require(s["producer"] == "operator" and len(refs) == 2 and refs[0] == offer["step_id"]
                    and refs[1] in runs and p["operation"] in ("search", "open")
                    and p["index"] == len(requested) < reads and s["step_id"] not in requested,
                    "public_budget")
            requested.add(s["step_id"])
        else:
            require(s["producer"] == "observer" and len(refs) == 1 and
                    refs[0] in requested-received, "public_receipt")
            received.add(refs[0])
            if p["status"] != "ok":
                failure(p["status"])
            totals["ok"] += int(p["status"] == "ok")
    totals["attempts"] += len(requested)


def reconcile(folder, pulses, *, measured=False,wide=False):
    maximum=archive_policy.IMAGE_BYTES if wide else vault.MAX_BYTES
    require(os.geteuid()>0, "unprivileged_reader")
    require(1<=len(pulses)<=archive_policy.EXTENDED, "checkpoints")
    previous,prev_usage,previous_offer,root=b"",b"",None,None
    night,day,extra=Counter(),Counter(),Counter()
    reads=Counter()
    exchanges=Counter()
    reports=[]
    measurements=[]
    for i,rec in enumerate(pulses,1):
        dialog=rec["state"]=="dialog"
        follow=rec["state"]=="follow"
        mixed=rec["state"]=="continuity"
        require(rec["checkpoint"]==i and ((dialog or follow or mixed) and i>1 or
                rec["state"] in ("partial","completed") and i<=interval.MAX_WAKES
                and not day and not extra),"sequence")
        totals=day if dialog else extra if follow else night
        identity=folder/f"v{i}"/"ids/pisces"
        info=checked_file(identity/"info.txt",16384).decode()
        rid=uid(dict(line.split("=",1) for line in info.splitlines())["root_trajectory"])
        require(root in (None,rid),"wrong_identity")
        root=rid
        log,_=adapter.find_log(identity/"trajectories",root)
        data=checked_file(log,maximum)
        require(data.startswith(previous) and len(data)>len(previous) and data.endswith(b"\n"),"log_prefix")
        steps=[parse(line,adapter.LINE_MAX) for line in data[len(previous):].splitlines()]
        if mixed:
            ledger=identity/"usage/llm.jsonl"
            usage=checked_file(ledger,maximum) if os.path.lexists(ledger) else b""
            offer=entry(steps,"library.offered")
            compat_history.verify_unprivileged(rec,previous_offer,offer,previous,data,root,usage,prev_usage)
            previous_offer,previous,prev_usage=offer,data,usage
            extra["continuity_periods"]+=1
            extra["continuity_calls"]+=rec["reserved"]
            if measured:
                measurements.append(rec["measure"])
            continue
        previous=data
        if i==1:
            # Exclude stock identity bootstrap records from autonomous counts.
            steps=steps[steps.index(entry(steps,"library.offered")):]
        prior_offer,selected=check_prompt(steps,i,root,previous_offer,dialog=dialog)
        check_reads(steps, prior_offer, reads)
        totals["web_comparisons"]+=check_comparisons(steps,previous_offer,prior_offer)
        previous_offer=prior_offer
        totals["candidates"]+=selected
        totals["steps"]+=len(steps)
        totals["web_snapshots"]+=len(prior_offer["payload"]["sources"])
        actual=Counter(s["type"] for s in steps)
        handle=None
        if "slack" in rec:
            require((dialog or follow) and prior_offer["payload"].get("slack")==("reply" if dialog else "note")
                    and not any(k in prior_offer["payload"] for k in ("public_reads","session")),
                    "wrong_transport")
            handle=check_exchange(steps,rec,exchanges)
        elif "inline" in rec:
            require(follow and "session" in rec and "slack" not in prior_offer["payload"],
                    "inline_private")
            handle=check_inline(steps,rec,exchanges)
        else:
            require(not actual["delivery"] and not actual["slack-draft"] and
                    "slack" not in prior_offer["payload"], "unexpected_delivery")
        if dialog:
            check_dialog(steps,actual,rec,handle or "local-operator")
            day["dialogs"]+=1
        elif follow:
            require((not actual["message"] or handle) and actual["shellm-run"]==1 and
                    rec["counts"]=={k:actual[k] for k in ACTIVITY}, "follow_events")
            if rec["complete"]:
                require(actual["final"] and not actual["error"] and not rec.get("unmetered"),
                        "follow_complete")
            extra["follows"]+=1
            outcome=wake_choice(steps,"completed" if rec["complete"] else "partial")
            extra[FOLLOW_CHOICES[outcome]]+=1
            # A legitimate request for rest can also occur after a finding.
            # The native fallback idle is emitted after the final block.
            rid=next(s["step_id"] for s in steps if s["type"]=="shellm-run")
            last=max((j for j,s in enumerate(steps) if s["type"]=="shell-output"
                      and s.get("run_id")==rid),default=-1)
            extra["follow_rest"]+=int(any(s["type"]=="idle" and s.get("run_id")==rid and
                s.get("source")=="monolith" for s in steps[:max(0,last)]))
            require(prior_offer["payload"].get("session")==rec.get("session"),"session_mismatch")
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
        if rec["state"]=="completed" or (follow and rec["complete"]):
            require(codes and codes[-1]==0,"failed_native_step")
        if "shell_exits" in rec:
            require(rec["shell_exits"]==codes, "shell_receipt")
        totals["bad_shell_exits"]+=sum(x!=0 for x in codes)
        totals["shell_blocks"]+=len(codes)
        ledger=identity/"usage/llm.jsonl"
        usage=checked_file(ledger,maximum) if os.path.lexists(ledger) else b""
        require(usage.startswith(prev_usage) and (not usage or usage.endswith(b"\n")), "ledger_prefix")
        rows=[parse(line,65536) for line in usage[len(prev_usage):].splitlines()]
        prev_usage=usage
        if "think_tok" in rec:
            require(number(rec["think_tok"],0,3*10**7,integer=True)==sum(
                    number(q["think_tok"],0,10**7,integer=True) for q in rows), "reasoning_usage")
        require(len(rows)+rec.get("unmetered",0)==rec["reserved"] and
                all(sum(q[k] for q in rows)==rec[k] for k in ("in_tok","out_tok")), "ledger")
        run_ids={s["step_id"] for s in steps if s["type"]=="shellm-run"}
        for item in rec.get("inline",[]):
            i=item["index"]
            sub=rows[i:i+item["calls"]]
            missing=rec.get("unmetered",0) if i+item["calls"]==rec["reserved"] else 0
            require(len(sub)+missing==item["calls"] and rows[i-1].get("run_id") in run_ids and
                    all(q.get("run_id") not in run_ids for q in sub) and
                    (i+len(sub)>=len(rows) or rows[i+len(sub)].get("run_id") in run_ids),
                    "inline_ledger")
        if measured:
            from . import telemetry
            measurements.append(telemetry.measure(rec,steps,rows,run_ids))
        totals["run_metered"]+=sum(row.get("run_id") in run_ids for row in rows)
        totals["other_metered"]+=sum(row.get("run_id") not in run_ids for row in rows)
        totals["metered"]+=len(rows)
    counts={k:night[k] for k in METRICS}
    counts.update(report_review.scores(reports,root))
    counts["dialog_calls"]=day["metered"]
    counts["dialogs"]=day["dialogs"]
    counts.update({k:exchanges[k] for k in SLACK_COUNTS})
    counts.update({k:extra[k] for k in FOLLOW_CHOICES.values()})
    counts.update(continuity_calls=extra["continuity_calls"],continuity_periods=extra["continuity_periods"])
    counts.update(follows=extra["follows"], follow_calls=extra["metered"], follow_rest=extra["follow_rest"],
                  public_attempts=reads["attempts"],
                  public_ok=reads["ok"], book_presentations=reads["books"])
    if measured:
        counts["measurements"]=measurements
    return counts


SLACK_COUNTS=("slack_exchanges","slack_received","slack_delivered","slack_simulated","slack_unconfirmed",
              "slack_failed","slack_skipped","slack_silent","slack_reply_failed")
METRICS=("steps","shell_blocks","bad_shell_exits","metered","web_snapshots","candidates","dialogs","dialog_calls",
         *SLACK_COUNTS,
         "continuity_periods","continuity_calls","follows","follow_calls","follow_rest",*FOLLOW_CHOICES.values(),"public_attempts","public_ok","book_presentations",
         "idle_within_run","idle_other","note_files","note_bytes","run_metered","other_metered","web_comparisons",*WAKE_CHOICES,
         "stdout_wakes","stderr_wakes",*report_review.METRICS)


def inspect(slot, records, *, pending=None, measured=False, returning=None):
    # Committed generations are immutable. Never take the live writer's lock.
    # A new generation can race the check without changing the inspected prefix.
    root,_=vault.layout(slot)
    if returning:
        marker=interval.read(root,"continuity.owner")
        require(pending is None and marker==interval.read(root,"incomplete") and
                returning["generation"]==len(records) and marker["root"]==returning["root"]
                and marker["guard"]==returning["guard_digest"],"return_incomplete")
    elif pending is None:
        require(not os.path.lexists(root/"incomplete"),"pending")
    else:
        require(interval.read(root,"incomplete")==pending and pending["previous"]==len(records),
                "moving_guard")
    require(vault.generation(root/"checkpoints",vault.classic_limit(root))==len(records),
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
          "/repo/contrib/pisces-h01/deploy/pisces-review","--reader-metrics" if measured else "--reader"]
    if archive_policy.image(root):
        cmd[-1]+="-wide"
    p=subprocess.run(cmd,input=canonical(records).encode(),capture_output=True,timeout=85,
                     env=dict(PATH="/usr/bin:/bin",LANG="C.UTF-8",TZ="UTC"))
    require(p.returncode==0,"inspection_failed")
    extra=sum(len(canonical(r.get("inline",[]))) for r in records if "inline" in r)
    metrics=fields(parse(p.stdout,65536+extra+32*len(records) if measured else 2048),
                   (*METRICS,"measurements") if measured else METRICS)
    if measured:
        from . import telemetry
        telemetry.checked(metrics["measurements"],records)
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
    require(metrics["slack_exchanges"]==sum(metrics[k] for k in SLACK_COUNTS[2:]) and
            metrics["slack_received"]<=metrics["slack_exchanges"],"slack_counts")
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
                    and 1<=len(x["efforts"])<=n and all(e in RECORDED_EFFORTS for e in x["efforts"]),
                    "effort_levels")
        number(x["web_reads"],0,sources,integer=True)
        number(x.get("unmetered",0),0,int(x["state"]=="partial"),integer=True)
        if x["state"]!="failed":
            number(x["in_tok"],0,integer=True)
            number(x["out_tok"],0,integer=True)
        expected.update(f"turn-{i:02}-{j}" for j in range(1,n+1))
    require(expected=={p.name for p in folder.glob("turn-*")}
            and all(interval.private(folder/name).stat().st_size==0 for name in expected), "turn_records")


def closed_marker(folder):
    continued=sorted(folder.glob("continued-*.json"))
    return folder/("closed" if not continued else "closed-"+continued[-1].stem.split("-")[-1])


def review(slot, audit=False, *, measured=False, pending=None, returning=None):
    require(audit or not measured,"metrics_require_audit")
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
    marker=closed_marker(folder)
    result.update(history=history,first_excerpt_presented=bool(ready),
                  closed=marker.is_file() and not status["running"],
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
        more=continuations(base, status, result["closed"],returning=returning)
        result["reconciled"]=inspect(slot,ready+more,measured=measured,pending=pending,returning=returning)
        stats=result["reconciled"]
        require(sum(stats[k] for k in WAKE_CHOICES)==len(ready) and
                sum(stats[k] for k in FOLLOW_CHOICES.values())==stats["follows"],"activity_counts")
        result["verified"]=True
    return result


def authorize_dialog(slot, live, seq, *, pending=None):
    """No inheritance of an interval's consent. The caller must also hold the slot lock."""
    s=review(slot, True, pending=pending)
    require(s["closed"] and not s["running"] and not s["paused"] and not s["stop_requested"]
            and s["real"] is live and s["verified"] and s["completed"]>0
            and seq==s["checkpoints"]+s["reconciled"]["dialogs"]+s["reconciled"]["follows"]
            +s["reconciled"]["continuity_periods"],
            "dialog_not_authorized")
    return s["reconciled"]


def commit_dialog(base, seq, live, report):
    r=report["result"]
    require(report["provider_turns"]==(r["calls"] if live else 0), "turns")
    # Keep manual grants distinct. Never overwrite an autonomous receipt and
    # never include message text, a user identifier or prompt in this file.
    item=dict(state="dialog", checkpoint=seq, real=live, reserved=r["calls"],
              submitted=report["provider_turns"], decision=r["decision"],
              presentations=r["presentations"], shell_exits=r["shell_exits"], **r["usage"])
    if "slack" in r:
        item["slack"]=r["slack"]
    vault.write_private(base/f"dialog-{seq:02}.json",canonical(item).encode())
    vault.sync_dir(base)


def commit_follow(base, seq, live, report, window=None):
    r=report["result"]
    require(report["provider_turns"]==(r["calls"] if live else 0) and r["edition"]==seq,
            "follow_accounting")
    item=dict(state="follow", checkpoint=seq, real=live, reserved=r["calls"],
              submitted=report["provider_turns"], complete=r["complete"], counts=r["counts"],
              unmetered=len(r["interrupted"]), shell_exits=r["shell_exits"], **r["usage"])
    if window is not None:
        item["session"] = window
        item["boundary"] = boundary(report)
    if "slack" in r:
        require(window is None,"private_exchange")
        item["slack"]=r["slack"]
    if "inline" in r:
        from .inline import validate
        require(window and "slack" not in r,"inline_private")
        validate(r["inline"],live,r["calls"])
        item["inline"]=r["inline"]
    vault.write_private(base/f"follow-{seq:02}.json",canonical(item).encode())
    vault.sync_dir(base)


def continuations(base, status, closed, *, returning=None):
    paths=sorted([*base.glob("dialog-*.json"), *base.glob("follow-*.json")],
                 key=lambda p:p.name.split("-",1)[-1])
    mixed=compat_history.periods(base,status["real"],returning=returning)
    count=len(paths)+len(mixed)
    require(not count or (closed and not status["running"] and count+status["checkpoints"]
                           <=vault.classic_limit(base)), "unclosed")
    entries=[]
    classic=iter(paths)
    for i in range(status["checkpoints"]+1,status["checkpoints"]+count+1):
        if i in mixed:
            entries.append(mixed[i])
            continue
        path=next(classic,None)
        require(path is not None,"missing_receipt")
        if path.name==f"follow-{i:02}.json":
            x=fields(interval.read(base,path.name),("state","checkpoint","real","reserved","submitted",
                     "complete","counts","shell_exits","unmetered","in_tok","out_tok"),
                     ("session","slack","boundary","inline"))
            require(x["state"]=="follow" and x["real"] is status["real"] and x["checkpoint"]==i
                    and x["submitted"]==(x["reserved"] if status["real"] else 0)
                    and type(x["complete"]) is bool, "bad_follow")
            maximum=(library.validate_window(x["session"])["requests_left"] if "session" in x else
                     interval.PER_WAKE)
            number(x["reserved"],1,maximum,integer=True)
            number(x["unmetered"],0,int(not x["complete"]),integer=True)
            if "boundary" in x:
                require("session" in x and "slack" not in x, "not_private")
                check_boundary(x["boundary"], x["complete"], x["unmetered"])
            if "inline" in x:
                from .inline import validate
                require("boundary" in x,"inline_private")
                validate(x["inline"],x["real"],x["reserved"])
            fields(x["counts"],ACTIVITY)
            entries.append(x)
            continue
        require(path.name==f"dialog-{i:02}.json","unexpected_dialog")
        x=fields(interval.read(base,path.name),("state","checkpoint","real","reserved","submitted",
            "decision","presentations","shell_exits","in_tok","out_tok"),("slack",))
        require(x["state"]=="dialog" and x["real"] is status["real"] and x["checkpoint"]==i
                and x["submitted"]==(x["reserved"] if status["real"] else 0)
                and x["decision"] in ("replied","no-reply"), "bad_dialog")
        number(x["reserved"],1,6,integer=True)
        number(x["presentations"],1,6,integer=True)
        entries.append(x)
    return entries


def check_dialog(steps,counts,rec,sender="local-operator"):
    messages=[s for s in steps if s["type"]=="message"]
    require(len(messages)==1+int(rec["decision"]=="replied")
            and counts["shellm-run"]==rec["presentations"]==sum(
                s.get("kind")=="h01.attention.presented" for s in steps)
            and not counts["error"],"dialog_events")
    first=messages[0]
    require(first["from"]==sender and first["to"]=="pisces", "sender")
    decisions=[s["decision"] for s in steps if s["type"]=="observation"
               and s.get("trigger_step")==first["step_id"] and s.get("source")=="responder"
               and s.get("decision") in ("replied","no-reply","reply-failed")]
    require(decisions==[rec["decision"]], "responder")
    if len(messages)==2:
        out=messages[1]
        require(out["reply_to"]==first["step_id"] and out["from"]=="pisces"
                and out["to"]==sender,"unbound_reply")


def check_exchange(steps,rec,counts):
    """No Slack client or secret is needed to reconcile a single frozen exchange."""
    import re
    from pisces_h01 import experience
    state=rec["slack"]
    dialog=rec["state"]=="dialog"
    network="slack" if rec["real"] else "slack-sim"
    require((state=="reply-failed" and rec.get("inline") is True and dialog) or
            state in (("delivered","failed","unconfirmed","skipped","no-reply") if rec["real"] else
                      ("simulated","skipped","no-reply")), "slack_status")
    intent="reply" if dialog else "note"
    def signals(topic):
        return [s for s in steps if s.get("kind")=="h01.observation.recorded" and
                s["payload"].get("detail",{}).get("topic")==network+"."+topic]
    start,=signals(intent)
    handle=start["payload"]["object"]
    require(re.fullmatch(r"slack-U[A-P]{15}-D[A-P]{15}",handle) and
            start["payload"]["detail"]["value"]=="reserved", "slack_scope")
    account=experience.account_id(network,handle)
    msgs=[s for s in steps if s["type"]=="message"]
    deliveries=[s for s in steps if s["type"]=="delivery"]
    controls=[s for s in steps if s.get("kind")=="h01.authority.changed"]
    drafts=[s for s in steps if s["type"]=="slack-draft"]
    out=state not in ("no-reply","reply-failed")
    require(len(msgs)==int(dialog)+int(out) and len(deliveries)==int(out)
            and len(controls)==2*int(out) and len(drafts)<=int(not dialog)
            and all(s.get("source")=="chat" for s in msgs), "slack_steps")
    if dialog:
        parent=msgs[0]
        attested=[s["payload"] for s in steps if s.get("kind")=="h01.relation.changed"
                  and s["payload"].get("op")=="attest"]
        require(parent["key"]=="slack."+start["step_id"] and len(attested)==1
                and attested[0]["step"]==parent["step_id"] and attested[0]["account"]==account
                and attested[0]["network"]==network and attested[0]["handle"]==handle,"slack_author")
        counts["slack_received"]+=1
    elif out:
        require(len(drafts)==1 and drafts[0]["source"]=="monolith" and
                drafts[0]["run_id"]==next(s["step_id"] for s in steps if s["type"]=="shellm-run")
                and drafts[0]["content"]==msgs[0]["content"] and "reply_to" not in msgs[0],"slack_draft")
    if out:
        outbound=msgs[-1]
        post,=deliveries
        approved,=signals("out")
        result,=signals("result")
        require(outbound["from"]=="pisces" and outbound["to"]==handle and
                all(k["payload"]["account"]==account and k["payload"]["contact"] is v and
                    k["producer"]=="operator" for k,v in zip(controls,(True,False))) and
                post["status"]==("skipped" if state=="simulated" else state) and post["to"]==handle
                and post["transport"]=="slack" and post["source"]=="slack-bridge"
                and post["trigger_step"]==outbound["step_id"]
                and approved["causal_refs"]==[start["step_id"],outbound["step_id"],controls[0]["step_id"]]
                and result["causal_refs"]==[approved["step_id"],post["step_id"]]
                and result["payload"]["detail"]["value"]==state and
                all(s["payload"]["object"]==handle for s in (approved,result)),"slack_delivery")
    else:
        require(not signals("out") and not signals("result"),"unexpected_post")
    counts["slack_exchanges"]+=1
    counts["slack_"+(state if out else "reply_failed" if state=="reply-failed" else "silent")]+=1
    return handle

def check_inline(steps,rec,counts):
    """Bind each receipt to a disjoint native chat slice and the continuing run."""
    from . import inline, telemetry
    entries=rec["inline"]
    posted=inline.validate(entries,rec["real"],rec["reserved"])
    require(sum(s["type"]=="message" for s in steps)==len(entries)+posted and
            sum(s["type"]=="delivery" for s in steps)==posted and
            sum(s.get("kind")=="h01.authority.changed" for s in steps)==2*posted and
            not any(s["type"]=="slack-draft" for s in steps),"inline_scope")
    run,=[s["step_id"] for s in steps if s["type"]=="shellm-run"]
    starts=[i for i,s in enumerate(steps) if s.get("kind")=="h01.observation.recorded" and
            s["payload"].get("detail",{}).get("topic") in ("slack.reply","slack-sim.reply")]
    stops=[i for i,s in enumerate(steps) if s["type"]=="feedback" and s.get("source")=="slack-bridge"]
    require(len(starts)==len(stops)==len(entries),"inline_count")
    last=-1
    owner=None
    for i,j,item in zip(starts,stops,entries):
        require(last<i<j and any(s["type"]=="shell-output" and s.get("run_id")==run
                for s in steps[last+1:i]) and not any(s["type"]=="final" for s in steps[:j]),
                "inline_position")
        piece=steps[i:j]
        require(not any(s["type"] in ("shell-output","shellm-run") for s in piece),"inline_overlap")
        outcome=item["decision"]
        meta=dict(state="dialog",slack=outcome,real=rec["real"],presentations=0,inline=True,
                  decision=outcome if outcome in inline.NO_POST else "replied")
        sender=check_exchange(piece,meta,counts)
        require(owner in (None,sender),"changed_pair")
        owner=sender
        check_dialog(piece,Counter(s["type"] for s in piece),meta,sender)
        trigger=next(s for s in piece if s["type"]=="message")
        timing=telemetry.latency(piece,outcome)
        require(item["compose_ms"]==timing["reply_ms"] and item["delivery_ms"]==timing["delivery_ms"],
                "inline_latency")
        row=steps[j]
        require(row.get("run_id")==run and row.get("trigger_step")==trigger["step_id"] and
                row["content"]==inline.feedback(trigger["content"],trigger["step_id"],outcome),
                "inline_feedback")
        last=j
    return owner
