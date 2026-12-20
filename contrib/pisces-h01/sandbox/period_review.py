"""Narrow, retrospective verification of the pre-fix protected-name terminal.

A finding is evidence only. No mutation, delivery, grant issuance, run, repair
or grant retry is performed here. The operator must supply separate terms.
"""
from __future__ import annotations

import os

from pisces_h01.codec import fields,hashed,key,require,uid
from pisces_h01.continuity.journal import digest,integer

SCHEMA="pisces.stage_incident/1"
KEYS=("schema","grant","epoch","state","request","receipt","evidence")


def incident(view,report):
    """Called inside the networkless replay. No content or filenames leave it."""
    if not view.grant or not report["ready"] or not report["proofs"]:
        return None
    units=[x for x in view.items("unit").values() if x.data["grant"]==view.grant]
    u=units[-1].data
    if u["provider"]!="deepseek" or u["role"]!="monolith" or u["mode"]!="tools":
        return None
    service=view.get("service",u["segment"])
    if not service or service.data.get("errors")!=["unverified_tool"]:
        return None
    s=service.data
    r=u.get("receipt") or {}
    p=r.get("protocol") or {}
    actions=[x for x in view.items("action").values() if x.data["grant"]==view.grant]
    if not (s["state"]=="closed" and s["role"]=="monolith" and s["code"]==1
            and s["owner"]==view.epoch==u["epoch"]==r["epoch"]
            and s["reason"]=="failed" and s["thread"]==u["thread"]
            and s["units"] and s["units"][-1]==u["request"]==r["request"] and s["jobs"]
            and u["state"]=="completed" and u["accounting"]=="known" and u["presented"]
            and u.get("cancel_at") is None and r["grant"]==view.grant
            and r["provider"]=="deepseek" and r["state"]=="completed" and r.get("usage")
            and r["harness_end"] and r["remote_end"] and r["calls"]==1 and r["retries"]==0
            and p.get("tail")=="tool_calls" and p["counts"]["calls"]==1
            and hashed(r)==report["proofs"][-1] and actions):
        return None
    a=actions[-1].data
    if not (a["request"]==u["request"] and a["role"]==u["role"] and a["run"]==s["run"]
            and a["thread"]==u["thread"] and a["epoch"]==view.epoch and a["call"]
            and a["id"]==s["jobs"][-1]==key("proposal",u["request"],a["call"])
            and a["state"]=="cancelled" and a["reason"]=="protected_name" and a["rc"]==0
            and a["capability"]=="staged_local" and a["attempts"]==1 and a.get("started")
            and a.get("result") and not a.get("denial") and a.get("pending") is None
            and a["effects"]==[] and not a.get("partial") and not a.get("published")
            and sum(x.data["request"]==u["request"] for x in actions)==1
            and all(x.data["state"] not in ("unknown","reconciled") for x in actions)
            and all(x.data["state"] not in ("unknown","reconciled") for x in units)):
        return None
    return dict(schema=SCHEMA,grant=uid(view.grant),epoch=integer(view.epoch,1),
                request=uid(u["request"]),state=digest(report["continuity_digest"]),
                receipt=hashed(r),evidence=hashed([s,u,a]))


def verify(path,info,frame,stamp,finding):
    """Bind the signed replay finding to the immutable external receipts."""
    fields(finding,KEYS)
    digest(finding["evidence"])
    summary=frame["summary"]
    require(finding["schema"]==SCHEMA and
            uid(finding["grant"])==info["authority"]["id"]==frame["grant"]==summary["grant"]
            and finding["state"]==frame["digest"]==stamp["digest"]
            and finding["epoch"]==stamp["epoch"]==frame["epoch"]==summary["epoch"]
            and stamp["ok"] is False and stamp["stopped"] and stamp["replay_matches"]
            and not stamp["automatic_resume"] and not stamp.get("recovered")
            and not any(stamp["pending"].values()) and "recovery" not in frame
            and summary["phase"]==stamp["reason"]=="segment_failed"
            and summary["failures"]==stamp["failures"]==["failed"]
            and summary["started"]==summary["ended"]>0 and not summary["role"]
            and not any(summary[k] for k in ("unanswered","mailbox","tools","queued","inflight","computing"))
            and not frame["mail"]["unknown"] and not frame["mail"]["fault"]
            and not frame["report"]["pending"] and frame["proof"]
            and finding["receipt"]==frame["proof"][-1] and not os.path.lexists(path/"stage")
            and not any(os.path.lexists(path/x) for x in ("owner-revoked","halt","drain","returned")),
            "unreviewed_failure")
    from .managed_period import read
    r=read(path/("receipt-%03d"%len(frame["proof"])))
    require(hashed(r)==finding["receipt"] and r["grant"]==finding["grant"]
            and r["epoch"]==finding["epoch"] and r["request"]==uid(finding["request"])
            and r["provider"]=="deepseek" and r["state"]=="completed" and r["usage"]
            and r["harness_end"] and r["remote_end"] and r["calls"]==1 and r["retries"]==0
            and r["protocol"]["tail"]=="tool_calls" and r["protocol"]["counts"]["calls"]==1,
            "review_terminal")
    return True


def linked(path,info,frame,stamp,child):
    """Historical use only. A failed seal remains failed; require its actual successor."""
    from . import period_span as span,managed_period as owner,period_queue
    if os.path.lexists(path/"drain"):
        return period_queue.linked(path,info,frame,stamp,child)
    from pisces_h01.config import private
    from pisces_h01.continuity.policy import Grant
    carry=child.get("carry",{})
    require(carry.get("block")==1 and carry.get("previous")==frame["grant"]
            and child["previous"]==stamp["generation"]==info["previous"]+1
            and child["previous_digest"]==stamp["digest"] and
            all(child[k]==info[k] for k in ("root","instance","original_guard")),
            "incident_history")
    parent=private(path.parent/("span-"+uid(carry["span"])),True)
    auth=owner.read(parent/"authority")
    terms=fields(auth["terms"],span.KEYS+span.EXTRA+("incident",))
    finding=terms["incident"]
    require(terms["schema"]==span.REVIEW and terms["allow"]==span.RESUME
            and hashed(terms)==auth["stamp"]==carry["authority"]
            and terms["previous"]==frame["grant"] and terms["guard"]==info["original_guard"]
            and terms["generation"]==stamp["generation"] and terms["id"]==carry["span"]
            and terms["predecessor_span"]==info["carry"]["span"]!=terms["id"] and
            terms["until"]==carry["until"]==info["carry"]["until"] and
            auth["started"]<=child["start"]<child["end"]<=terms["until"]
            and terms["prefix"]==stamp["compatibility"]["prefix"]["sha256"]
            and verify(path,info,frame,stamp,finding),"incident_history")
    prior=span.prior_span(path.parent,info,auth["started"],review=finding)
    g=Grant.load(child["authority"])
    require(g.purpose=="private" and g.paired_dm and g.terra_spent==terms["terra_spent"]
            and g.flash_paid_micro==terms["paid_micro_cny"] and g.initiative_limit==terms["initiatives"]
            and g.backends["deepseek"].max_output==terms["flash_output"] and
            all(terms[k]==prior[k] for k in ("guard","study","export","material","target",
                                            "max_output","terra_limit","peak_micro_cny","until")),
            "incident_history")
    return True
