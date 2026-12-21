"""Close a quiescent failed admission, without creating provider or delivery receipts.

Only an already checkpointed controller with no possible unacknowledged
effects qualifies. The old stage remains intact. Its unprivileged copy is
the only place a reconciliation event can be appended. Never runs a model,
dispatcher, native tool, Slack client or external request.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
import os
from pathlib import Path
import tempfile

from pisces_h01 import budget,native_model
from pisces_h01.codec import hashed,require,uid
from pisces_h01.config import Control,private
from pisces_h01.continuity.journal import Journal,change,replay
from pisces_h01.continuity.ledger import Ledger
from pisces_h01.continuity.policy import Controls,Grant,MIXED
from pisces_h01.store import connect
from . import continuity_vault as cv,period_grant,period_service,vault


def outer(base,guard,path,info):
    """Positive proof for every admitted unit, including correspondence of the three ledgers."""
    from .managed_period import read
    g=Grant.load(info["authority"])
    require(path.name=="v2-"+g.id and info["original_guard"]==hashed(guard) and
            info["instance"]==guard["instance"] and g.policy_version in ("compat.2",MIXED) and g.paired_dm
            and guard["profile"]==g.profiles[0].model==(
                period_grant.LIVE if g.purpose=="private" else native_model.SIMULATED)
            and not period_service.held(path/"grant") and
            all(not os.path.lexists(path/k) for k in ("drained","sealed","halt","returned")),"unreviewed_effect")
    from . import period_late as late
    files=sorted(path.glob("reservation-*"))
    mixed=g.policy_version==MIXED
    count=len(list(path.glob("receipt-*")))
    interrupted=late.candidate(path,g,count,info)
    limited=bool(mixed and info.get("carry",{}).get("manual") is True
                 and g.flash_paid_micro is None and 0<count==len(files))
    auxiliary=bool(mixed and not interrupted and info.get("carry",{}).get("monetary") is True
                   and g.flash_paid_micro is not None and 0<count==len(files))
    # The quiet-drain race guard writes an empty mtime marker on input.
    # It has no send authority. Never discount other files or data here.
    mail=list(path.glob("mail-*"))
    edge=path/"mail-edge"
    if edge in mail:
        require(private(edge).stat().st_size==0,"invalid_mail_edge")
        mail.remove(edge)
    require(len(files)==count+int(mixed and not (limited or auxiliary or interrupted))
            and (count<g.calls or interrupted and count==g.calls) and
            (not mixed or 0<count<=len(files)<=g.calls) and
            (limited or auxiliary or interrupted or not mail),"missing_terminal")
    tickets=[]
    unused=None
    if interrupted:
        require(not limited and not (path/"owner-revoked").exists(),"feedback_scope")
        tickets=late.evidence(path,info)
    for n,entry in enumerate(() if interrupted else files,1):
        b=read(entry)
        require(entry.name==f"reservation-{n:03}" and b["ordinal"]==n and
                b["grant"]==g.id and b["policy"]==g.fingerprint and b["provider"] in g.backends
                and b["model"]==g.backends[b["provider"]].model,"reservation_mismatch")
        if n>count:
            require(mixed and b["provider"]=="deepseek" and b["role"]=="monolith"
                    and not os.path.lexists(path/f"receipt-{n:03}"),"outer_not_refused")
            unused=dict(request=uid(b["request"]),ordinal=n,packet=b["hash"],stamp=hashed(b),
                        epoch=b["epoch"],segment=uid(b["segment"]))
            break
        r=read(path/f"receipt-{n:03}")
        truncated=limited and n==count
        invalid=auxiliary and n==count
        if invalid:
            from pisces_h01.continuity.providers.deep_wire import correctable
            require(b["role"]=="monolith" and b["provider"]=="deepseek" and
                    correctable(r) and r["reason"]=="unknown_tool" and
                    r["usage"]["in_tok"]<=g.backends["deepseek"].max_input and
                    r["usage"]["out_tok"]<=b["receive"],"unverified_refusal")
        if truncated:
            require(b["provider"]=="codex" and b["role"]=="monolith" and
                    b["receive"]==g.receive and r.get("reason")=="output_limit" and
                    r.get("usage",{}).get("out_tok",0)>b["receive"] and r["retries"]==0,
                    "unverified_limit")
        require(entry.name==f"reservation-{n:03}" and b["ordinal"]==n and
                b["grant"]==g.id and b["policy"]==g.fingerprint and
                r["grant"]==g.id and r["request"]==b["request"] and r["epoch"]==b["epoch"]
                and r["provider"]==b["provider"] and r["model"]==b["model"]
                and r["harness_end"] and r["remote_end"] and r["state"]==("rejected" if truncated or invalid else "completed") and r["usage"]
                and {"in_tok","out_tok"}<=r["usage"].keys(),"receipt_mismatch")
        tickets.append([uid(r["request"]),n,b["hash"],hashed(r)])
    confirmed={}
    if limited or auxiliary or interrupted:
        # A post is irrevocable. Match each earlier reply against the exact
        # request and output id in the sandbox before permitting any handoff.
        for entry in path.glob("mail-attempt-*"):
            post=read(entry)
            ident=uid(post["key"])
            result=read(path/("mail-receipt-"+ident))
            require(entry.name=="mail-attempt-"+ident and result["key"]==ident and
                    post["grant"]==result["grant"]==g.id and post["purpose"]=="reply" and
                    post["index"]==1 and post["request"] in {t[0] for t in tickets[:-1]} and
                    result["status"]==("delivered" if g.purpose=="private" else "simulated"),
                    "past_send_uncertain")
            confirmed[ident]=[uid(post["request"]),uid(post["out"]),post["version"]]
        require(len(mail)==2*len(confirmed),"mail_unsettled")
    from . import period_tail
    return dict(grant=asdict(g),generation=info["previous"]+1,root=info["root"],
                recap_tail=bool(interrupted and period_tail.selected(info)),
                prefix=info["prefix"],tickets=tickets,unused=unused,interrupted_feedback=interrupted,
                limit=tickets[-1][0] if limited else None,confirmed=confirmed,auxiliary=auxiliary)


def copied(home,source,body):
    """Runs inside the existing no-network controller. No credentials or outside paths."""
    from .period_controller import posts
    require(os.geteuid() and not any(home.iterdir()) and source.is_mount(),"isolated_copy")
    vault._copy(source,home,personal=True,wide=body["wide"])
    c=Control(home/"private")
    g=Grant.load(body["grant"])
    expected=body["tickets"]
    unused=body.get("unused")
    mixed=g.policy_version==MIXED
    if body.get("interrupted_feedback"):
        from . import period_late
        return period_late.reconcile(c,g,body)
    if body.get("auxiliary"):
        return auxiliary_close(c,g,body)
    limit=body.get("limit")
    confirmed=body.get("confirmed",{})
    require(mixed==bool(unused or limit) and not (unused and limit)
            and (limit or not confirmed),"recovery_scope")
    v=replay(c)
    cv.check_guard(c,body["guard"],v)
    stage=cv.inspect(c,body["guard"],body["generation"])
    require(stage["root"]==body["root"] and v.grant==g.id and
            cv.anchor(c,body["prefix"]["bytes"])==body["prefix"] and
            stage["pending"]["unmetered"]==1 and
            not any(x for k,x in stage["pending"].items() if k!="unmetered"),"not_quiescent")
    latest=v.get("checkpoint","latest",required=True)
    require(latest.ref==v.frontier and latest.data["epoch"]==v.epoch and
            latest.data["generation"]==body["generation"] and
            v.get("grant",g.id,required=True).data["fingerprint"]==g.fingerprint,
            "closed_checkpoint_required")
    cap=budget.snapshot(c.directory)
    require(cap["paused"] and cap["calls_used"]==len(expected)+int(bool(unused)),"local_mirror")
    with closing(connect(c.directory/budget.FILENAME,read_only=True)) as db:
        mirror=[list(x) for x in db.execute("SELECT id,ordinal,sha FROM mirror ORDER BY ordinal")]
        tail=[[unused["request"],unused["ordinal"],unused["packet"]]] if unused else []
        require([list(t[:3]) for t in expected]+tail==mirror and
                tuple(db.execute("SELECT id,policy FROM owner").fetchone())==(g.id,g.fingerprint),
                "local_mirror")
    events=[v.detail(x)["facts"] for x in v.order if v.events[x]["grant"]==g.id
            and v.events[x]["kind"]=="runtime.closed"]
    require(len(events)==1 and events[0]["attempted"]==events[0]["returned"]
            and not events[0]["blocked"] and events[0]["reserved"]==len(expected)+1,
            "incomplete_controller")
    rows=[r for r in v.items("unit").values() if r.data["grant"]==g.id]
    require(len(rows)==len(expected)+1,"local_pending")
    for item,record in zip(expected,rows):
        x=record.data
        if limit and item[0]==limit:
            from pisces_h01.continuity.native import terminal_limit
            require(item==expected[-1] and terminal_limit(x) and events[0]["reason"]=="segment_failed"
                    and events[0]["blockers"]==["rejected"],"limit_not_terminal")
        else:
            require(x["state"]=="completed","prior_unit_failed")
        require(x["epoch"]==v.epoch and x["accounting"]=="known"
                and x["request"]==item[0] and x["payload_hash"]==item[2] and
                hashed(x["receipt"])==item[3] and x["mirror"]["ordinal"]==item[1],
                "prior_unit_proof")
    denied=rows[-1]
    u=denied.data
    r=u["receipt"]
    require(u["epoch"]==v.epoch and u["role"]==("monolith" if unused else "responder") and u["state"]=="rejected"
            and u["accounting"]=="unknown" and not u.get("presented") and not u.get("mirror")
            and not u.get("wire_hash") and u["request"] not in {t[0] for t in expected}
            and r["state"]=="rejected" and r["reason"]=="before_dispatch" and r["usage"] is None
            and r["activity_hash"] is None and r["calls"] is None and r["remote_end"] and r["harness_end"],
            "not_proven_unsent")
    jobs=[r for r in v.items("reply").values() if r.data["grant"]==g.id]
    status={k:("delivered" if g.purpose=="private" else "simulated") for k in confirmed}
    prior_state="sent" if g.purpose=="private" else "simulated"
    post_hash=hashed({k:prior_state for k in confirmed})
    sent={r.data["id"]:[r.data["unit"],r.data["out"],r.data["version"]]
          for r in jobs if r.data["state"]==prior_state}
    require(sent==confirmed and posts(v)==post_hash and jobs and
            all(r.data["ticket"]["instance"]==r.data["id"] and
                (r.data["id"] in sent or r.data["state"]=="failed" and
                 r.data.get("reason")=="no_completion" and not r.data.get("out")) for r in jobs)
            and not any(r.data["grant"]==g.id for r in v.items("part").values()),"outbound_review")
    version=v.get("dependency","paired.conversation",required=True).version
    current=[job for job in jobs if job.data["version"]==version]
    require(len(current)==1,"composition_review")
    x=current[0].data
    if unused:
        # Only the gateway's *local* task-is-None branch can emit before_dispatch.
        # Both mirrors must independently identify the same last unused reservation.
        require(u["provider"]=="deepseek" and u["request"]==unused["request"]
                and u["payload_hash"]==unused["packet"] and u["segment"]==unused["segment"]
                and u["epoch"]==unused["epoch"] and unused["ordinal"]==len(rows)
                and all(not job.data.get("unit") for job in jobs)
                and u["readset"].get("paired.conversation")==version-1
                and x["source"] not in u["manifest"]["shown"]
                and v.get("inbox",x["source"],required=True).data["observation"]["source"]=="paired.dm"
                and all(job.data["id"]==x["id"] or job.data["version"]<version for job in jobs),
                "unsubmitted_interrupt")
    else:
        require(len(jobs)==1+len(sent) and x["id"] not in sent and x.get("unit")==u["request"] and
                x["source"] in u["manifest"]["shown"] and u["provider"]=="codex" and
                all(values[2]<version for values in confirmed.values()),
                "composition_review")
    units={t[0] for t in expected}
    actions=[a.data for a in v.items("action").values() if a.data.get("grant")==g.id]
    require(all(a["request"] in units and not a.get("pending") and
                (a["state"]=="finished" or (mixed and a["state"]=="failed"
                 and a.get("reason")=="command_error" and type(a.get("rc")) is int and a["rc"]>0
                 and not a.get("effects"))) for a in actions),"action_review")
    # New audit epoch with no execution authority. The rejected receipt remains identical.
    j=Journal(c)
    mark=dict(schema="pisces.unsubmitted/1",proof=hashed(expected),old_epoch=v.epoch,
              refused=uid(u["request"]),prior_digest=v.checksum(),incoming=uid(x["id"]),
              attempted=events[0]["attempted"],prior_phase=events[0]["reason"],
              prior_failure_count=len(events[0]["blockers"]),local_slots=1)
    if limit:
        mark["limit"]=limit
        mark["proof"]=hashed([expected,confirmed])
    if unused:
        mark["outer"]=unused
        mark["proof"]=hashed([expected,unused])
    with j.owner(v.instance,g.id,domain=g.purpose,policy=dict(recovery_only=True)):
        require(j.epoch==v.epoch+1 and j.get("unit",u["request"]).ref==denied.ref,"changed_unit")
        j.emit("compute.reconciled",[change("unit",u["request"],denied,
               dict(u,accounting="not_submitted",evidence=mark["proof"]))],
               [denied.ref,current[0].ref,latest.ref],mark)
        j.emit("runtime.closed",facts=dict(reason="recovery_only",new_calls=0,new_effects=0))
        require(not any(cv.unsettled(j).values()),"reconciliation_incomplete")
        signature=j.checksum()
        account=Ledger(j,Controls(g)).report()
        require(account["used"]==len(rows) and not account["pending"]
                and account["providers"][u["provider"]]["unsettled"]==1,"accounting_review")
        # The external receipt ledger contains admitted requests only. The denied
        # local slot stays visible and is deducted separately from any successor.
        account.update(used=len(expected),remaining=g.calls-len(rows),refused_local=1)
        lane=account["providers"][u["provider"]]
        lane.update(units=lane["units"]-1,unsettled=0,refused_local=1)
        if unused:
            lane["committed"]-=u["held"]
        executed=sum(a["state"]=="finished" for a in actions)
    require(replay(c).checksum()==signature and posts(j)==post_hash,"recovery_changed")
    # Export only the terminal class and exit status. No command or result text.
    kinds=("staged_local","sandbox_job","memory_read","world_query")
    activity=[[[a["capability"] if a.get("capability") in kinds else "local",a.get("rc")]
               for a in actions if a["request"]==t[0]] for t in expected]
    return dict(grant=g.id,epoch=j.epoch,digest=signature,root=c.root,recovery=mark,
        activity=activity,
        summary=dict(phase="recovered",grant=g.id,failures=[],started=mark["attempted"],
                     ended=mark["attempted"],inflight=0,tools=0,mailbox=0,unanswered=1),
        report=account,channels=g.calls,confirmed_hash=post_hash,actions=executed,
        proof=[t[3] for t in expected],refused_proof=hashed(r),
        mail=dict(version=x["version"],received=len(jobs),attempts=len(status),
                  sent=list(status.values()).count("delivered"),
                  simulated=list(status.values()).count("simulated"),unknown=False,
                  fault=False,proof=hashed(status)))


def auxiliary_close(c,g,body):
    """A fully metered bad tool call followed only by local, unsubmitted maintenance.

    Verify the outside ledger, the inner mirror, the inbox and all posted replies
    independently. A missing final checkpoint is admissible only at runtime.stopped.
    No delivery ticket, unanswered question or authorization is transferred.
    """
    from pisces_h01.continuity.providers.deep_wire import correctable
    from .period_controller import posts
    v=replay(c)
    stage=cv.inspect(c,body["guard"],body["generation"])
    expected=body["tickets"]
    confirmed=body["confirmed"]
    previous=v.get("checkpoint","latest",required=True)
    pending=stage["pending"]
    require(g.flash_paid_micro is not None and g.policy_version==MIXED and
            v.grant==g.id and stage["root"]==body["root"] and
            cv.anchor(c,body["prefix"]["bytes"])==body["prefix"] and
            v.get("grant",g.id,required=True).data["fingerprint"]==g.fingerprint and
            previous.data["generation"]+1==body["generation"] and
            v.events[v.frontier]["kind"]=="runtime.stopped" and
            v.events[v.frontier]["grant"]==g.id and pending["unmetered"]==2 and
            not any(n for k,n in pending.items() if k!="unmetered"),"auxiliary_frontier")
    events=[v.detail(ref)["facts"] for ref in v.order if v.events[ref]["grant"]==g.id
            and v.events[ref]["kind"]=="runtime.closed"]
    rows=[r for r in v.items("unit").values() if r.data["grant"]==g.id]
    require(len(rows)==len(expected)+2<=g.calls and len(events)==1 and
            events[0]["reason"]=="ownership_loss" and not events[0]["blocked"] and
            events[0]["attempted"]==events[0]["returned"] and
            events[0]["reserved"]==len(rows) and events[0]["blockers"]==["revoked"] and
            all(x.data["state"]=="closed" for x in v.items("service").values()
                if x.data["owner"]==v.epoch),"auxiliary_stop")
    for item,row in zip(expected,rows):
        x=row.data
        require(x["epoch"]==v.epoch and x["accounting"]=="known" and
                x.get("presented") and x["request"]==item[0] and x["payload_hash"]==item[2]
                and hashed(x["receipt"])==item[3] and x["mirror"]["ordinal"]==item[1]
                and (x["state"]=="completed" if item!=expected[-1] else
                     x["state"]=="rejected" and correctable(x["receipt"])),"auxiliary_receipt")
    denied=rows[-2:]
    for row,role in zip(denied,("notes","recap")):
        x=row.data
        r=x["receipt"]
        require(x["epoch"]==v.epoch and x["provider"]=="codex" and x["role"]==role and
                x["accounting"]=="unknown" and x["state"]==r["state"]=="rejected" and
                r["reason"]=="before_dispatch" and r["activity_hash"] is None and r["usage"] is None
                and r["remote_end"] and r["harness_end"] and r["calls"] is None and
                not x.get("presented") and not x.get("mirror") and not x.get("wire_hash")
                and x["request"] not in {t[0] for t in expected},"auxiliary_dispatch")
    # The local mirror is written before reserve is attempted across the
    # socket. Only the recap reached this stage. Neither reached the host.
    local=denied[-1].data
    with closing(connect(c.directory/budget.FILENAME,read_only=True)) as db:
        mirror=[list(x) for x in db.execute("SELECT id,ordinal,sha FROM mirror ORDER BY ordinal")]
        require(tuple(db.execute("SELECT id,policy FROM owner").fetchone())==(g.id,g.fingerprint)
                and mirror==[list(t[:3]) for t in expected]+[
                     [local["request"],len(expected)+1,local["payload_hash"]]]
                and budget.snapshot(c.directory)["calls_used"]==len(mirror),"auxiliary_mirror")
    prior_state="sent" if g.purpose=="private" else "simulated"
    status={k:("delivered" if g.purpose=="private" else "simulated") for k in confirmed}
    post_hash=hashed({k:prior_state for k in confirmed})
    version=v.get("dependency","paired.conversation",required=True).version
    jobs=[x.data for x in v.items("reply").values() if x.data["grant"]==g.id]
    require(all(x["state"]==prior_state and x["ticket"]["instance"]==x["id"]
                and x["version"]<=version for x in jobs) and
            {x["id"]:[x["unit"],x["out"],x["version"]] for x in jobs}==confirmed and
            posts(v)==post_hash and all(x.data["grant"]!=g.id for x in v.items("part").values())
            and not any(x.data["state"] in ("queued","running") for x in v.items("followup").values()),
            "auxiliary_messages")
    actions=[x.data for x in v.items("action").values() if x.data.get("grant")==g.id]
    require(all(a["request"] in {t[0] for t in expected[:-1]} and not a.get("pending") and
            a["state"]=="finished" and a["rc"]==0 for a in actions),"auxiliary_effects")
    mark=dict(schema="pisces.maintenance-close/1",invalid_tool=expected[-1][0],
              proof=hashed([expected,confirmed,mirror]),old_epoch=v.epoch,
              refused=[uid(x.data["request"]) for x in denied],prior_digest=v.checksum(),
              attempted=events[0]["attempted"],prior_phase=events[0]["reason"],
              prior_failure_count=len(events[0]["blockers"]),local_slots=len(denied))
    j=Journal(c)
    with j.owner(v.instance,g.id,domain=g.purpose,policy=dict(recovery_only=True)):
        for item in denied:
            x=item.data
            require(j.epoch==v.epoch+1 and j.get("unit",x["request"]).ref==item.ref,"changed_unit")
            j.emit("compute.reconciled",[change("unit",x["request"],item,
                   dict(x,accounting="not_submitted",evidence=mark["proof"]))],
                   [item.ref,v.frontier,previous.ref],mark)
        require(not any(cv.unsettled(j).values()),"reconciliation_incomplete")
        j.emit("runtime.closed",facts=dict(reason="recovery_only",new_calls=0,new_effects=0))
        cv.checkpoint(j,body["guard"],body["generation"],g.policy_version,
                      list(g.profiles[0].domains),allowed=tuple(g.backends))
        signature=j.checksum()
        account=Ledger(j,Controls(g)).report()
        lane=account["providers"]["codex"]
        require(account["used"]==len(rows) and not account["pending"] and lane["unsettled"]==2
                and not account["providers"]["deepseek"]["unsettled"],"auxiliary_account")
        account.update(used=len(expected),remaining=g.calls-len(rows),refused_local=2)
        lane.update(units=lane["units"]-2,unsettled=0,refused_local=2)
    require(replay(c).checksum()==signature and posts(j)==post_hash,"recovery_changed")
    kinds=("staged_local","sandbox_job","memory_read","world_query")
    activity=[[[a["capability"] if a.get("capability") in kinds else "local",a["rc"]]
               for a in actions if a["request"]==t[0]] for t in expected]
    return dict(grant=g.id,epoch=j.epoch,digest=signature,root=c.root,recovery=mark,activity=activity,
        summary=dict(phase="recovered",grant=g.id,failures=[],started=mark["attempted"],
                     ended=mark["attempted"],inflight=0,tools=0,mailbox=0,unanswered=0),
        report=account,channels=g.calls,confirmed_hash=post_hash,actions=len(actions),
        proof=[t[3] for t in expected],refused_proof=[hashed(t.data["receipt"]) for t in denied],
        mail=dict(version=version,received=sum(not x.get("prior_job") for x in jobs),attempts=len(status),
                  sent=list(status.values()).count("delivered"),
                  simulated=list(status.values()).count("simulated"),unknown=False,
                  fault=False,proof=hashed(status)))


def inspect(base,guard,path,mode):
    from . import managed_period as owner
    info=owner.read(path/"grant")
    body=outer(base,guard,path,info)
    if mode=="verify-closed":
        with tempfile.TemporaryDirectory(dir="/tmp") as temp:
            dest=Path(temp)/"copy"
            owner.provision(dest)
            return owner.execute(dest,base,guard,"recover",source=path/"stage",**body)
    require(mode=="seal-closed","recovery_mode")
    dest=path/"recovered"
    return owner.execute(dest,base,guard,"recover",source=path/"stage",**body)


def start(base,guard,mode):
    from . import managed_period as owner,archive_policy
    pending,past=owner.latest(base,guard)
    require(len(pending)==1 and archive_policy.personal(base)
            and (not os.geteuid() or guard["profile"]==native_model.SIMULATED),
            "operator_only")
    path=pending[0]
    info=owner.read(path/"grant")
    owner.ownership(base,guard,info)
    prior=owner.check(base,guard)
    require(prior["ready"] and info["previous"]==prior["generation"] and
            info["root"]==prior["root"] and info["prefix"]==prior["prefix"]
            and info["previous_digest"]==prior["continuity_digest"],"prior_mismatch")
    outer(base,guard,path,info)
    def review(kind):
        if period_service.parent(base,guard):
            return period_service.snapshot(kind,base,info["authority"]["id"])
        return inspect(base,guard,path,kind)
    proof=review("verify-closed")
    if mode=="verify-closed":
        return dict(ok=True,mode=mode,previous=info["previous"],stopped=True,
                    reserved=len(proof["proof"]),unsubmitted=proof["recovery"]["local_slots"],attempts=proof["mail"]["attempts"],executions=proof["actions"],
                    interrupted_feedback=proof["recovery"].get("local_slots")==0,
                    output_limit=bool(proof["recovery"].get("limit")),
                    invalid_tool=bool(proof["recovery"].get("invalid_tool")),
                    new_calls=0,new_effects=0,automatic_resume=False)
    require(mode=="seal-closed" and not os.path.lexists(path/"recovered"),"review_only")
    owner.provision(path/"recovered")
    frame=review(mode)
    require(frame["recovery"]==proof["recovery"] and frame["proof"]==proof["proof"]
            and frame["refused_proof"]==proof["refused_proof"],"stage_changed")
    owner.save(path,"drained",frame)
    return owner.commit(base,guard,path,info["previous"])
