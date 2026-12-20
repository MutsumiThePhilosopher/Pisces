"""Review the old queue cancellation race without rewriting an unsuccessful seal.

Only signed, fully metered runs with one queued native invocation and a separate
in-flight unit at the drain are eligible. There is no recovery or delivery here.
"""
from __future__ import annotations

import os

from pisces_h01.codec import fields,hashed,require,uid
from pisces_h01.config import private
from pisces_h01.continuity.journal import digest,integer
from pisces_h01.continuity.policy import Grant

SCHEMA="pisces.paired.until/6"
ALLOW="manual-reviewed-queue-drain-original-clock"
PROOF="pisces.queue_withdrawal/1"
KEYS=("schema","grant","state","epoch","request","at","receipt","evidence")


def finding(view,report):
    """Inside the isolated replay. Never classify a failed *submission* as a cancelled wait."""
    if not view.grant or not report["ready"] or not report["proofs"]:
        return None
    services=[r for r in view.items("service").values() if r.data["owner"]==view.epoch]
    bad=[r for r in services if r.data.get("reason")=="failed"]
    if len(bad)!=1:
        return None
    rejected,=bad
    s=rejected.data
    if not (s["state"]=="closed" and s["role"]=="monolith" and s["errors"]==["not_permitted"]
            and s["code"]==1 and s["units"] and s["jobs"] and
            all(r.data["state"]=="closed" and (r is rejected or
                r.data["code"]==0 and not r.data["errors"] and
                r.data["reason"] in ("local_final","drain")) for r in services)):
        return None
    events=[view.events[k] for k in view.order if view.events[k]["grant"]==view.grant]
    marks=[e for e in events if e["kind"]=="runtime.drain"]
    if len(marks)!=1:
        return None
    mark,=marks
    f=view.detail(mark["event"])["facts"]
    at=mark["ingested"]
    if f.get("queued")!=1 or not f.get("active"):
        return None
    units=[r for r in view.items("unit").values() if r.data["grant"]==view.grant]
    if not units:
        return None
    last=units[-1]
    u=last.data
    runs=[r for r in services if r.data["segment"]==u["segment"]]
    if not (u["request"]==f["active"] and u["role"]=="monolith" and u["thread"]!=s["thread"]
            and len(runs)==1 and runs[0].data["reason"]=="drain"
            and u["request"]==runs[0].data["units"][-1] and
            u["reserved_at"]<=at<=u["ended_at"] and
            view.events[rejected.ref]["seq"]>mark["seq"] and
            all(e["kind"] not in ("compute.reserved","input.presented","runtime.opened")
                for e in events if e["seq"]>mark["seq"]) and
            not any(e["kind"]=="runtime.control" and view.detail(e["event"])["facts"].get("reason")!="drain"
                    for e in events)):
        return None
    if sorted(x.data["request"] for x in units)!=sorted(k for r in services for k in r.data["units"]):
        return None
    for item in units:
        data=item.data
        receipt=data.get("receipt") or {}
        if not (data["state"]=="completed" and data["accounting"]=="known"
                and data["presented"] and not data.get("cancel_at")
                and receipt.get("state")=="completed" and receipt["provider"]==data["provider"]
                # Codex reports usage and retry count but does not report a
                # remote RPC count. DeepSeek has one metered HTTP submission.
                and ((data["provider"]=="codex" and receipt["calls"] is None and receipt["retries"]==0)
                     or (data["provider"]=="deepseek" and receipt["calls"]==1 and receipt["retries"] in (None,0)))
                and receipt["harness_end"] and receipt["remote_end"]
                and receipt.get("usage") and receipt["request"]==data["request"]):
            return None
    if [hashed(x.data["receipt"]) for x in units]!=report["proofs"]:
        return None
    actions=[r.data for r in view.items("action").values() if r.data["grant"]==view.grant]
    if (not actions or sorted(a["id"] for a in actions)!=sorted(k for r in services for k in r.data["jobs"])
            or any(a["state"]!="finished" or a["rc"]!=0 or a.get("partial") or a.get("pending")
                   or not a.get("result") or a.get("refusals")
                   or a["ended"]>at and a["request"]!=u["request"] for a in actions)):
        return None
    previous=view.get("unit",s["units"][-1],required=True).data
    if previous["segment"]!=s["segment"] or previous["ended_at"]>at:
        return None
    for kind in ("reply","part","followup"):
        for r in view.items(kind).values():
            if r.data["grant"]==view.grant and r.data["state"]!="sent":
                return None
    return dict(schema=PROOF,grant=view.grant,state=digest(report["continuity_digest"]),
                epoch=view.epoch,request=u["request"],at=at,receipt=report["proofs"][-1],
                evidence=hashed([mark,f,s,previous,u,runs[0].data,actions]))


def verify(path,info,frame,seal,proof):
    """Match the signed replay to the held grant, both stop markers and all operator receipts."""
    from . import managed_period as owner,period_service,period_status
    require(proof,"queue_review_required")
    fields(proof,KEYS)
    digest(proof["evidence"])
    carry=info["carry"]
    summary=frame["summary"]
    folder=private(path.parent/("span-"+uid(carry["span"])),True)
    end=owner.read(folder/"closed")
    m=frame["mail"]
    g=Grant.load(info["authority"])
    at=integer(proof["at"],1)
    require(proof["schema"]==PROOF and uid(proof["grant"])==g.id==frame["grant"]==summary["grant"]
            and g.purpose=="private" and g.paired_dm and g.terra_spent is not None
            and proof["state"]==frame["digest"]==seal["digest"] and
            proof["epoch"]==frame["epoch"]==seal["epoch"]==summary["epoch"]
            and not period_service.held(path/"grant") and
            seal["ok"] is end["ok"] is False and seal["stopped"] and end["stopped"]
            and not seal["automatic_resume"] and not end["automatic_resume"]
            and seal["replay_matches"] and not seal.get("recovered") and "recovery" not in frame
            and not any(seal["pending"].values()) and not frame["report"]["pending"]
            and summary["phase"]==seal["reason"]==end["reason"]=="segment_failed"
            and summary["failures"]==seal["failures"]==["failed"]
            and summary["started"]==summary["ended"]>0 and not summary["role"]
            and not any(summary[k] for k in ("unanswered","mailbox","tools","queued","inflight","computing"))
            and m==seal["mail"] and not m["unknown"] and not m["fault"] and m["attempts"]==m["sent"]
            and m["received"]<=m["sent"] and end["blocks"]==carry["block"]
            and info["start"]<=at//1000<=end["ended"]<end["until"]==carry["until"]
            and not any(os.path.lexists(path/k) for k in ("stage","owner-revoked","returned"))
            and frame["proof"] and proof["receipt"]==frame["proof"][-1],"queue_not_settled")
    for p in (path,folder):
        require(os.path.lexists(p/"drain") and not os.path.lexists(p/"halt"),"queue_stop")
        marker=private(p/"drain").stat()
        require(marker.st_size==0 and 0<=at-marker.st_mtime_ns//1000000<=3000,"queue_clock")
    for r in path.glob("mail-receipt-*"):
        require(owner.read(r)["status"]=="delivered" and
                private(r).stat().st_mtime_ns//1000000<=at,"queue_delivery")
    rows=list(period_status.usage_rows(path,g))
    require(len(rows)==len(frame["proof"]) and all(r["resolved"] and not r["withdrawn"]
            for r in rows) and rows[-1]["id"]==uid(proof["request"]) and
            rows[-1]["sample"]["role"]=="monolith" and
            rows[-1]["start"]<=at<=rows[-1]["end"] and
            all(x["end"]<=at for x in rows[:-1]),"queue_receipt")
    for i,row in enumerate(rows,1):
        receipt=owner.read(path/f"receipt-{i:03}")
        require(receipt["state"]=="completed" and receipt.get("usage") and
                hashed(receipt)==frame["proof"][i-1],"queue_unmetered")
    return True


def linked(path,info,frame,seal,child):
    """For historical reads only. Check the actual successor and unchanged authority."""
    from . import managed_period as owner,period_span as span
    carry=child["carry"]
    auth=owner.read(private(path.parent/("span-"+uid(carry["span"])),True)/"authority")
    t=fields(auth["terms"],span.KEYS+span.EXTRA+("window","withdrawal"))
    prior=owner.read(private(path.parent/("span-"+uid(info["carry"]["span"])),True)/"authority")
    earlier=prior["terms"]
    g=Grant.load(child["authority"])
    require(t["schema"]==SCHEMA and t["allow"]==ALLOW and span.window_scope(t,earlier)
            and t["id"]==carry["span"] and t["predecessor_span"]==earlier["id"]==info["carry"]["span"]
            and prior["stamp"]==hashed(earlier)==info["carry"]["authority"]
            and t["previous"]==carry["previous"]==frame["grant"] and carry["block"]==1
            and child["previous"]==t["generation"]==seal["generation"]==info["previous"]+1
            and t["prefix"]==seal["compatibility"]["prefix"]["sha256"]
            and child["previous_digest"]==seal["digest"] and t["guard"]==info["original_guard"]
            and all(child[k]==info[k] for k in ("root","instance","original_guard"))
            and t["until"]==carry["until"]==info["carry"]["until"]
            and auth["stamp"]==carry["authority"]==hashed(t) and carry["inbox_start"]==info["carry"]["inbox_start"]
            and auth["started"]<=child["start"]<child["end"]<=t["until"]
            and g.paired_dm and g.purpose=="private" and g.terra_spent==t["terra_spent"]
            and g.flash_paid_micro==t["paid_micro_cny"] and g.initiative_limit==t["initiatives"]
            and g.backends["deepseek"].max_output==t["flash_output"] and
            all(t[k]==earlier[k] for k in ("guard","study","export","material","target",
                   "max_output","terra_limit","peak_micro_cny","until","flash_output","wide","window"))
            and verify(path,info,frame,seal,t["withdrawal"]),"queue_history")
    return True
