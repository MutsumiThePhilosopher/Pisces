"""Manual handoff after a proven unsent note and a superseded, unstarted tool.

Both parts are checked independently: the isolated replay proves that the
proposal never ran and the inbox job never acquired a lease. The host reconciles
the stopped service, paired deliveries, provider receipts and spending. Neither
a generic service failure nor a missing receipt qualifies.
"""
from __future__ import annotations

import os

from pisces_h01.codec import fields,hashed,key,require,uid
from pisces_h01.config import private
from pisces_h01.continuity.cognition_compute import known_unsent
from pisces_h01.continuity.journal import digest
from pisces_h01.continuity.policy import Grant,MIXED

PROOF="pisces.crossed/1"
ALLOW="reviewed-crossing-unchanged-funding"
KEYS=("schema","grant","state","epoch","request","receipt","withdrawn","incoming","ticket","evidence")


def missed(x):
    return (x.get("state")=="failed" and x.get("reason")=="no_completion"
            and x.get("lease") is None and not any(k in x for k in
                ("unit","out","claimed","body_hash","delivery","prior_job","outcome"))
            and x.get("ticket",{}).get("instance")==x.get("id"))


def finding(view,report):
    """Return only opaque references after a complete, quiescent replay."""
    if not view.grant or not report["ready"] or len(report["proofs"])<2:
        return None
    def owned(kind):
        return [r.data for r in view.items(kind).values() if r.data.get("grant")==view.grant]
    units=owned("unit")
    if len(units)<2 or not known_unsent(units[-1]) or units[-1]["role"]!="notes":
        return None
    u,n=units[-2:]
    r=u["receipt"]
    p=r.get("protocol") or {}
    if not (u["provider"]=="deepseek" and u["role"]=="monolith" and u["mode"]=="tools"
            and n["provider"]=="codex" and r["calls"]==1 and p.get("tail")=="tool_calls"
            and p.get("counts",{}).get("calls")==1 and
            [hashed(x["receipt"]) for x in units]==report["proofs"]
            and all(x["state"]=="completed" and x["accounting"]=="known" and x["presented"]
                    and not x.get("cancel_at") and x["receipt"]["usage"] and
                    x["receipt"]["harness_end"] and x["receipt"]["remote_end"] for x in units[:-1])):
        return None
    services=[r.data for r in view.items("service").values() if r.data["owner"]==view.epoch]
    failed=[x for x in services if x["reason"]=="failed"]
    mono=[x for x in failed if x["role"]=="monolith"]
    empty=[x for x in failed if x["role"]=="responder"]
    if not (len(failed)==2 and len(mono)==len(empty)==1
            and not empty[0]["units"] and not empty[0]["jobs"] and empty[0]["errors"]
            and set(empty[0]["errors"])=={"slack_disabled"}
            and all(x["state"]=="closed" and x["reason"] in
                    ("failed","local_final","stale","yield") for x in services)
            and sorted(x["request"] for x in units)==sorted(k for x in services for k in x["units"])):
        return None
    s=mono[0]
    acts=owned("action")
    affected=[x for x in acts if x["request"]==u["request"]]
    if not (s["errors"]==["unverified_tool"] and s["code"]==1 and s["segment"]==u["segment"]
            and s["units"][-1]==u["request"] and s["jobs"] and len(affected)==1
            and all(x["state"] in ("finished","failed","cancelled")
                    and not x.get("partial") and not x.get("pending") and
                    (x is affected[0] or x["state"]!="cancelled" and x.get("result")) for x in acts)
            and sorted(x["id"] for x in acts)==sorted(k for x in services for k in x["jobs"])):
        return None
    a=affected[0]
    if not (a["state"]=="cancelled" and a["reason"]=="action_stale"
            and a["id"]==s["jobs"][-1]==key("proposal",u["request"],a["call"])
            and a["thread"]==u["thread"] and a["run"]==s["run"]
            and a["role"]=="monolith" and a["capability"]=="staged_local"
            and a["epoch"]==u["epoch"]==n["epoch"]==view.epoch
            and a["attempts"]==0 and a.get("rc") is None and not a.get("started")
            and not a.get("result") and not a["effects"] and not a.get("refusals")):
        return None
    replies=owned("reply")
    late=[x for x in replies if x["state"]!="sent"]
    if not (len(late)==1 and missed(late[0]) and late[0]["thread"]==empty[0]["thread"]
            and late[0]["epoch"]==view.epoch and late[0]["ticket"].get("real") is True
            and late[0]["ordinal"]==max(x["ordinal"] for x in replies)
            and all(x["state"]=="sent" for k in ("part","followup") for x in owned(k))):
        return None
    x=late[0]
    return dict(schema=PROOF,grant=uid(view.grant),state=digest(report["continuity_digest"]),
                epoch=view.epoch,request=uid(u["request"]),receipt=hashed(r),
                withdrawn=uid(n["request"]),incoming=uid(x["id"]),ticket=hashed(x),
                evidence=hashed([s,empty[0],a,u,n,x]))


def verify(path,info,frame,seal,proof):
    from . import managed_period as owner,period_epoch as epoch,period_service,period_status
    require(type(proof) is dict,"crossing_review_required")
    fields(proof,KEYS)
    digest(proof["ticket"])
    digest(proof["evidence"])
    uid(proof["incoming"])
    g=Grant.load(info["authority"])
    carry=info["carry"]
    folder=private(path.parent/("span-"+uid(carry["span"])),True)
    auth=owner.read(folder/"authority")
    end=owner.read(folder/"closed")
    summary=frame["summary"]
    m=frame["mail"]
    require(proof["schema"]==PROOF and uid(proof["grant"])==g.id==frame["grant"]==summary["grant"]
            and g.purpose=="private" and g.paired_dm and g.policy_version==MIXED and g.managed_image
            and proof["state"]==frame["digest"]==seal["digest"]
            and proof["epoch"]==frame["epoch"]==seal["epoch"]==summary["epoch"]
            and not period_service.held(path/"grant")
            and auth["terms"]["schema"] in epoch.SCHEMAS and auth["terms"]["id"]==carry["span"]
            and auth["stamp"]==carry["authority"]==hashed(auth["terms"])
            and seal["ok"] is end["ok"] is False and seal["stopped"] and end["stopped"]
            and not seal["automatic_resume"] and not end["automatic_resume"]
            and seal["replay_matches"] and not seal.get("recovered") and "recovery" not in frame
            and not any(seal["pending"].values()) and not frame["report"]["pending"]
            and summary["phase"]==seal["reason"]==end["reason"]=="segment_failed"
            and summary["failures"]==seal["failures"]==["failed"]
            and summary["started"]==summary["ended"]>0 and not summary["role"]
            and not any(summary[k] for k in ("unanswered","mailbox","tools","queued","inflight","computing"))
            and m==seal["mail"] and not m["unknown"] and not m["fault"] and m["attempts"]==m["sent"]
            and m["received"]==m["sent"]+1 and end["blocks"]==carry["block"]
            and info["start"]<=end["ended"]<end["until"]==carry["until"]
            and not any(os.path.lexists(d/k) for d in (path,folder)
                        for k in ("stage","owner-revoked","returned","halt","drain"))
            and len(frame["proof"])>=2 and proof["receipt"]==frame["proof"][-2],"crossing_unsettled")
    rows=list(period_status.usage_rows(path,g))
    require(len(rows)==len(frame["proof"]) and all(x["resolved"] for x in rows)
            and not any(x["withdrawn"] for x in rows[:-1]) and rows[-1]["withdrawn"]
            and rows[-1]["id"]==uid(proof["withdrawn"]) and rows[-1]["provider"]=="codex"
            and rows[-1]["sample"]["role"]=="notes" and rows[-2]["id"]==uid(proof["request"])
            and rows[-2]["sample"]["role"]=="monolith" and rows[-2]["provider"]=="deepseek",
            "crossing_receipts")
    for i,row in enumerate(rows,1):
        r=owner.read(path/f"receipt-{i:03}")
        require(hashed(r)==frame["proof"][i-1] and r["remote_end"] and r["harness_end"]
                and r["request"]==row["id"] and (r["state"]=="completed" and r["usage"] and
                r["retries"] in (0,None) if i<len(rows) else r["state"]=="rejected"
                and r["reason"]=="changed_before_send" and r["calls"]==0
                and not r["usage"] and not r["activity_hash"]),"crossing_meter")
    return True


def linked(path,info,frame,seal,child):
    from . import managed_period as owner,period_epoch as epoch
    carry=child["carry"]
    auth=owner.read(private(path.parent/("span-"+uid(carry["span"])),True)/"authority")
    if "terminal" in auth:
        from . import period_terminal
        return period_terminal.linked(path,info,frame,seal,child,auth)
    current=auth["terms"]
    old=info["carry"]
    parent=owner.read(private(path.parent/("span-"+uid(old["span"])),True)/"authority")["terms"]
    proof=auth.get("crossing")
    require(current["schema"]==epoch.CONTINUE and current["allow"]==ALLOW
            and current.get("reviewed")==hashed(proof) and current["id"]==carry["span"]
            and auth["stamp"]==carry["authority"]==hashed(current)
            and current["previous"]==carry["previous"]==frame["grant"] and carry["block"]==1
            and current["predecessor_span"]==parent["id"]==old["span"]
            and current["generation"]==seal["generation"]==child["previous"]==info["previous"]+1
            and child["previous_digest"]==seal["digest"]
            and current["prefix"]==seal["compatibility"]["prefix"]["sha256"]
            and all(child[k]==info[k] for k in ("root","instance","original_guard"))
            and current["guard"]==info["original_guard"] and old["inbox_start"]==carry["inbox_start"]
            and all(current[k]==parent[k] for k in epoch.FIXED+("funding","until","context","study","pair","owl"))
            and carry["owl"]==parent["owl"] and carry["until"]==current["until"]
            and auth["started"]<=child["start"]<child["end"]<=current["until"]
            and verify(path,info,frame,seal,proof),"crossing_history")
    return True
