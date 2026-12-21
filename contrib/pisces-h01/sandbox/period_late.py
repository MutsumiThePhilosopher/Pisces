"""Offline proof for a lost tool channel or one reviewed post-recap journal interruption.

No model, Slack, or execution authority. Reconcile only a fully stopped owner,
with a real terminal for every outer reservation and every attempted effect.
Retain the original crashed image. A separate handoff still needs funding.
"""
from __future__ import annotations

from contextlib import closing
import os
from time import time

from pisces_h01 import budget
from pisces_h01.codec import hashed,require,uid
from pisces_h01.config import private
from pisces_h01.continuity.cognition_compute import known_unsent
from pisces_h01.continuity.journal import Journal,digest,integer,replay
from pisces_h01.continuity.ledger import Ledger
from pisces_h01.continuity.policy import Controls,Grant,MIXED
from pisces_h01.store import connect
from . import continuity_vault as cv,period_service,period_tail

SCHEMA="pisces.closed-feedback/1"
PHASE="feedback_interrupted"
FOLLOW="reviewed-tool-boundary-same-funds"


def terminal(r):
    p=r.get("protocol") or {}
    return (r["provider"]=="deepseek" and r["state"]=="completed" and p.get("tail")=="tool_calls"
            and p.get("counts",{}).get("calls")==1 and r["usage"]
            and r["calls"]==1 and r["retries"]==0 and r["remote_end"] and r["harness_end"])


def candidate(path,g,count,info=None):
    from .managed_period import read
    return bool(g.managed_image and g.policy_version==MIXED and g.paired_dm and not g.web_reads
                and count and (path/f"receipt-{count:03}").exists()
                and (terminal(read(path/f"receipt-{count:03}"))
                     or info and period_tail.selected(info) and count==86 and g.purpose=="private")
                and not os.path.lexists(path/f"actions-{count:03}"))


def evidence(path,info):
    from .managed_period import read
    g=Grant.load(info["authority"])
    count=len(list(path.glob("reservation-*")))
    require(0<count<=g.calls and count==len(list(path.glob("receipt-*")))
            and candidate(path,g,count,info) and not period_service.held(path/"grant")
            and not any(os.path.lexists(path/k) for k in ("drain","returned","owner-revoked","halt")),
            "feedback_frontier")
    if g.purpose=="private":
        from . import period_epoch
        carry=info["carry"]
        folder=private(path.parent/("span-"+uid(carry["span"])),True)
        auth=read(folder/"authority")
        if period_tail.selected(info):
            period_tail.outer(path,info,auth,g)
        require(auth["stamp"]==hashed(auth["terms"])==carry["authority"]
                and auth["terms"]["schema"] in period_epoch.SCHEMAS
                and carry["until"]==auth["terms"]["until"] and not (folder/"halt").exists(),
                "feedback_funding")
    rows=[]
    for i in range(1,count+1):
        b=read(path/f"reservation-{i:03}")
        r=read(path/f"receipt-{i:03}")
        require(b["ordinal"]==i and b["policy"]==g.fingerprint and b["grant"]==g.id
            and b["provider"] in g.backends and b["model"]==g.backends[b["provider"]].model
            and all(r[k]==b[k] for k in ("grant","epoch","provider","request","model"))
            and r["remote_end"] and r["harness_end"],"feedback_receipt")
        sent=r["state"]=="completed"
        if sent:
            require(r["usage"] and 0<r["usage"]["in_tok"]<=g.backends[b["provider"]].max_input
                    and 0<r["usage"]["out_tok"]<=b["receive"] and r["retries"]==0
                    and (r["calls"]==1 if b["provider"]=="deepseek" else
                         b["provider"]=="codex" and r["calls"] is None),"feedback_usage")
        else:
            require(known_unsent(dict(receipt=r,state=r["state"],accounting="withdrawn")),
                    "feedback_ambiguous")
        rows.append([uid(r["request"]),i,digest(b["hash"]),hashed(r),sent])
    role="recap" if period_tail.selected(info) else "monolith"
    require(len({x[0] for x in rows})==count and b["role"]==role,"feedback_order")
    return rows


def reconcile(c,g,body):
    from .period_controller import posts
    v=replay(c)
    guard=body["guard"]
    grant=g.id
    stage=cv.inspect(c,guard,body["generation"])
    old=v.get("checkpoint","latest",required=True)
    recap=body.get("recap_tail") is True
    require(stage["ready"] and c.root==body["root"] and v.grant==grant
            and cv.anchor(c,body["prefix"]["bytes"])==body["prefix"]
            and old.data["generation"]==body["generation"]-1 and old.data["epoch"]+1==v.epoch
            and v.events[v.frontier]["kind"]==("runtime.clock" if recap else "runtime.stopped")
            and not any(cv.unsettled(v).values()),"feedback_stage")
    facts=[v.detail(k)["facts"] for k in v.order if v.events[k]["grant"]==grant
           and v.events[k]["kind"]=="runtime.closed"]
    if recap:
        require(not facts and g.purpose=="private","recap_already_closed")
    else:
        require(len(facts)==1 and facts[0]["reason"]=="ownership_loss" and not facts[0]["blocked"]
                and facts[0]["blockers"]==["revoked"] and facts[0]["attempted"]==facts[0]["returned"]
                and facts[0]["reserved"]==len(body["tickets"]), "feedback_not_stopped")
    def owned(kind):
        return [r.data for r in v.items(kind).values() if r.data.get("grant")==grant]
    units=owned("unit")
    tickets=body["tickets"]
    require(len(units)==len(tickets) and units and
            budget.snapshot(c.directory)["calls_used"]==len(tickets),"feedback_counts")
    with closing(connect(c.directory/budget.FILENAME,read_only=True)) as db:
        mirror=[list(x) for x in db.execute("SELECT id,ordinal,sha FROM mirror ORDER BY ordinal")]
        require(mirror==[x[:3] for x in tickets] and
                tuple(db.execute("SELECT id,policy FROM owner").fetchone())==(grant,g.fingerprint),
                "feedback_mirror")
    for u,row in zip(units,tickets,strict=True):
        require(u["request"]==row[0] and u["epoch"]==v.epoch and u["payload_hash"]==row[2]
                and hashed(u["receipt"])==row[3] and not u.get("cancel_at")
                and (u["state"]=="completed" and u["accounting"]=="known" and u.get("presented")
                     and u["mirror"]["ordinal"]==row[1] if row[4] else known_unsent(u)),
                "feedback_unit")
    last=units[-1]
    actions=owned("action")
    services=[x.data for x in v.items("service").values() if x.data["owner"]==v.epoch]
    final=[a for a in actions if a["request"]==last["request"]]
    require(services and all(s["state"]=="closed" and s["reason"] in
                ("stale","local_final","yield","revoked","output_limit","proposal_rejected") for s in services)
            and sum(s["reason"]=="revoked" for s in services)==1
            and any(s["reason"]=="revoked" and s["role"]=="monolith" and s["units"]
                    and s["units"][-1]==last["request"] and s["segment"]==last["segment"] for s in services)
            and sorted(u["request"] for u in units)==sorted(k for s in services for k in s["units"])
            and sorted(a["id"] for a in actions)==sorted(k for s in services for k in s["jobs"]),
            "feedback_services")
    if recap:
        count=period_tail.released(v,stage,body,units,services,actions,body["confirmed"])
    else:
        count=facts[0]["attempted"]
        require(terminal(last["receipt"]) and len(final)==1 and final[0]["call"]
                and final[0]["state"]=="finished" and final[0]["rc"]==0 and not final[0]["effects"]
                and not final[0].get("refusals"),"feedback_effects")
    require(all(a["request"] in {r[0] for r in tickets if r[4]} and a["result"]
                and a["epoch"]==v.epoch and not a.get("partial") and not a.get("pending")
                and all(f["receipt"] and f["operation"] in ("publish","append") for f in a["effects"])
                and (a["state"]=="finished" and a["rc"]==0 or
                     a["state"]=="failed" and a["reason"]=="command_error" and a["rc"]!=0)
                for a in actions),"feedback_effects")
    confirmed=body["confirmed"]
    expected="sent" if g.purpose=="private" else "simulated"
    replies=owned("reply")
    match={r["id"]:[r["unit"],r["out"],r["version"]] for r in replies if r["state"]==expected}
    conv=v.get("dependency","paired.conversation")
    version=conv.version if conv else 0
    post_hash=hashed({k:expected for k in confirmed})
    require(posts(v)==post_hash and match==confirmed and not owned("part") and not owned("followup")
            and all(r["ticket"]["instance"]==r["id"] and r["version"]<=version
                    and (r["id"] in match or r["state"]=="dropped" and r["reason"]=="grouped"
                         and not r.get("out") and not r.get("unit")
                         and any(p[2]>r["version"] for p in match.values())) for r in replies)
            and (not replies or any(p[2]==version for p in match.values())),"feedback_mail")
    mark=dict(schema=SCHEMA,prior_phase=period_tail.PHASE if recap else "ownership_loss",local_slots=0,attempted=count,
              old_epoch=v.epoch,prior_digest=v.checksum(),frontier=v.frontier,
              terminal=last["request"],action=None if recap else hashed(final[0]),proof=hashed([tickets,confirmed]))
    if recap:
        mark["boundary"]=period_tail.BOUNDARY
    j=Journal(c)
    with j.owner(v.instance,grant,domain=g.purpose,policy=dict(recovery_only=True)):
        require(j.epoch==v.epoch+1 and not any(cv.unsettled(j).values()),"changed_frontier")
        j.emit("runtime.closed",refs=[v.frontier],facts=dict(reason=PHASE,proof=mark,new_calls=0,new_effects=0))
        cv.checkpoint(j,guard,body["generation"],g.policy_version,list(g.profiles[0].domains),
                      allowed=tuple(g.backends))
        signature=j.checksum()
        account=Ledger(j,Controls(g)).report()
    require(replay(c).checksum()==signature and posts(j)==post_hash and not account["pending"]
            and account["used"]==len(tickets),"feedback_replay")
    status={k:("delivered" if g.purpose=="private" else "simulated") for k in confirmed}
    account["refused_local"]=0
    kinds=("staged_local","sandbox_job","memory_read","world_query")
    activity=[[[a["capability"] if a.get("capability") in kinds else "local",a["rc"]]
               for a in actions if a["request"]==t[0]] for t in tickets]
    return dict(grant=grant,epoch=j.epoch,digest=signature,root=c.root,recovery=mark,activity=activity,
        summary=dict(phase=PHASE,grant=grant,failures=[PHASE],started=count,ended=count,
                     inflight=0,computing=0,tools=0,mailbox=0,queued=0,unanswered=0),
        report=account,channels=g.calls,confirmed_hash=post_hash,
        actions=sum(a["state"]=="finished" for a in actions),
        proof=[t[3] for t in tickets],refused_proof=[],
        mail=dict(version=version,received=sum(not x.get("prior_job") for x in replies),
            attempts=len(status),sent=list(status.values()).count("delivered"),
            simulated=list(status.values()).count("simulated"),unknown=False,
            fault=False,proof=hashed(status)))


def is_closed_frame(frame):
    mark=frame.get("recovery",{})
    return mark.get("schema")==SCHEMA


def verify(path,info,frame,stamp):
    from .managed_period import read
    g=Grant.load(info["authority"])
    if not is_closed_frame(frame) or g.purpose!="private":
        return False
    entries=evidence(path,info)
    mark=frame["recovery"]
    summary,mail=frame["summary"],frame["mail"]
    carry=info["carry"]
    folder=private(path.parent/("span-"+uid(carry["span"])),True)
    end=read(folder/"closed")
    recap=period_tail.selected(info)
    if recap:
        period_tail.archived(mark,entries,stamp,frame)
    require(mark["local_slots"]==0 and not frame["refused_proof"] and mark["old_epoch"]+1==stamp["epoch"]
            and stamp["epoch"]==frame["epoch"] and stamp["recovered"] and stamp["interrupted"]
            and stamp["unsubmitted"]==stamp["new_calls"]==stamp["new_effects"]==0
            and stamp["digest"]==frame["digest"] and stamp["generation"]==info["previous"]+1
            and g.id==frame["grant"]==summary["grant"] and mark["terminal"]==entries[-1][0]
            and mark["prior_phase"]==(period_tail.PHASE if recap else "ownership_loss")
            and stamp["replay_matches"] and stamp["stopped"]
            and stamp["ok"] is end["ok"] is False and not any(stamp["pending"].values())
            and not stamp["automatic_resume"] and not end["automatic_resume"] and end["stopped"]
            and stamp["reason"]==summary["phase"]==end["reason"]==PHASE
            and stamp["failures"]==summary["failures"]==[PHASE]
            and mark["attempted"]==summary["started"]==summary["ended"]>0
            and end["blocks"]==carry["block"] and end["until"]==carry["until"]
            and end["proof"]==hashed(mark) and frame["proof"]==[x[3] for x in entries]
            and not frame["report"]["pending"] and stamp["mail"]==mail
            and mail["sent"]==mail["attempts"] and not mail["fault"] and not mail["unknown"]
            and not any(summary[k] for k in ("unanswered","mailbox","tools","queued","inflight","computing"))
            and (path/"stage").is_dir() and not (path/"stage").is_symlink(),"feedback_lineage")
    return True


def linked(path,info,frame,stamp,child):
    from . import managed_period as owner,period_epoch
    carry=child["carry"]
    record=owner.read(private(path.parent/("span-"+uid(carry["span"])),True)/"authority")
    terms=record["terms"]
    return (carry["block"]==1 and carry["previous"]==frame["grant"]==terms["previous"]
            and terms["predecessor_span"]==info["carry"]["span"] and terms["id"]==carry["span"]
            and record["stamp"]==carry["authority"]==hashed(terms)
            and terms["generation"]==child["previous"]==stamp["generation"]
            and terms["prefix"]==stamp["compatibility"]["prefix"]["sha256"]
            and child["previous_digest"]==stamp["digest"] and period_epoch.continuation(terms,PHASE)
            and verify(path,info,frame,stamp))


def close_span(path,info,frame,stamp):
    """Record a failed, stopped span with a proof, never a successful drain."""
    from .managed_period import save
    if info["authority"]["purpose"]=="private":
        carry=info["carry"]
        folder=private(path.parent/("span-"+uid(carry["span"])),True)
        require(not os.path.lexists(folder/"closed"),"already_closed")
        save(folder,"closed",dict(blocks=carry["block"],ok=False,automatic_resume=False,
             until=carry["until"],ended=int(time()),reason=PHASE,stopped=True,proof=hashed(frame["recovery"])))
        require(verify(path,info,frame,stamp),"feedback_not_verified")
