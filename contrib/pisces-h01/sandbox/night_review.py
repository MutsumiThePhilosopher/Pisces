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

from pisces_h01 import adapter, attention
from pisces_h01.codec import (canonical, fields, number, parse, require, uid)
from . import interval, sealed, vault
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


def check_prompt(steps, index, root, prior):
    offer=entry(steps,"library.offered")
    selection=entry(steps,"attention.selected")
    receipt=entry(steps,"attention.presented")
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
            and ("untrusted_opening" in library) is (index==1), "different_edition")
    return offer, len(rendered["candidates"])


def reconcile(folder, pulses):
    require(os.geteuid()>0, "unprivileged_reader")
    require(1<=len(pulses)<=interval.MAX_WAKES, "checkpoints")
    previous,prev_usage,previous_offer,root=b"",b"",None,None
    totals=Counter()
    for i,rec in enumerate(pulses,1):
        require(rec["checkpoint"]==i and rec["state"] in ("partial","completed"),"sequence")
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
        prior_offer,selected=check_prompt(steps,i,root,previous_offer)
        previous_offer=prior_offer
        totals["candidates"]+=selected
        totals["steps"]+=len(steps)
        totals["web_snapshots"]+=len(prior_offer["payload"]["sources"])
        actual=Counter(s["type"] for s in steps)
        require(not actual["message"] and not actual["delivery"] and actual["shellm-run"]==1,
                "unexpected_chat")
        require(rec["counts"]=={k:actual[k] for k in ACTIVITY}
                and rec["web_reads"]==len(prior_offer["payload"]["sources"]),"counts")
        codes=[s["exit"] for s in steps if s["type"]=="shell-output"]
        if "shell_exits" in rec:
            require(rec["shell_exits"]==codes, "shell_receipt")
        totals["bad_shell_exits"]+=sum(x!=0 for x in codes)
        totals["shell_blocks"]+=len(codes)
        ledger=identity/"usage/llm.jsonl"
        usage=checked_file(ledger) if os.path.lexists(ledger) else b""
        require(usage.startswith(prev_usage) and (not usage or usage.endswith(b"\n")), "ledger_prefix")
        rows=[parse(line,65536) for line in usage[len(prev_usage):].splitlines()]
        prev_usage=usage
        require(len(rows)+rec.get("unmetered",0)==rec["reserved"] and
                all(sum(q[k] for q in rows)==rec[k] for k in ("in_tok","out_tok")), "ledger")
        totals["metered"]+=len(rows)
    return {k:totals[k] for k in METRICS}


METRICS=("steps","shell_blocks","bad_shell_exits","metered","web_snapshots","candidates")


def inspect(slot, records):
    # Committed generations are immutable. Never take the live writer's lock.
    # A new generation can race the check without changing the inspected prefix.
    root,_=vault.layout(slot)
    require(not (root/"incomplete").exists(),"pending")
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
        number(metrics[k],0,10**8,integer=True)
    return metrics


def review(slot, audit=False):
    base=vault._path(slot,False)
    folder=base.parent/(base.name+".interval")
    status=interval.state(folder)
    receipts=[interval.read(folder,f"pulse-{i:02}.json") for i in range(1,status["started"]+1)]
    require(len(receipts)<=status["planned"]<=interval.MAX_WAKES and 0<=status["reserved"]<=
            status["started"]*interval.PER_WAKE and status["every"]==interval.INTERVAL, "limits")
    history=[]
    ready=[]
    for i,x in enumerate(receipts,1):
        state=x["state"]
        require(x["index"]==i and state in ("completed","partial","failed","in_progress"),"index")
        require(status["start"]<=x["scheduled"]<=x["started"]<status["until"],"schedule")
        if i>1:
            require(x["scheduled"]-receipts[i-2]["scheduled"]>=interval.INTERVAL,"overlap")
        history.append(dict(index=i,utc=x["started"],elapsed=x.get("ended",x["started"])-x["started"],
                            state=state,reserved=x.get("reserved"),unmetered=x.get("unmetered")))
        if state in ("completed","partial"):
            require(all(x[k] is True for k in ("replay","ledger","paused","presented"))
                    and x["draft_opening"] is (i==1) and x["checkpoint"]==i
                    and x["submitted"]==(x["reserved"] if status["real"] else 0), "receipt")
            ready.append(x)
    result={k:status[k] for k in ("start","until","every","running","paused","stop_requested","real",
            "model_calls","planned","started","completed","failed","partial","checkpoints","submitted",
            "reserved","unmetered","in_tok","out_tok","native_totals","web_reads","external_messaging")}
    result.update(history=history,first_excerpt_presented=bool(ready),
                  closed=(folder/"closed").is_file(),usage_cost=None,verified=False)
    if audit:
        require(ready and len(ready)==len(history) and sum(x["reserved"] for x in ready)==status["reserved"],
                "incomplete_or_busy")
        result["reconciled"]=inspect(slot,ready)
        result["verified"]=True
    return result
