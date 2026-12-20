"""Receipt checks for the old full-span Slack clock fault.

This does not turn a failed handoff into success, retry a post, or grant
a fresh budget. Only the operator may request a bound successor.
"""
from __future__ import annotations

import os

from pisces_h01.codec import fields,hashed,require,uid
from pisces_h01.config import private
from pisces_h01.continuity.policy import Grant, FLASH_LONG
from . import managed_period as owner,period_review,period_service,period_queue

SCHEMA="pisces.paired.until/4"
ALLOW="manual-inbox-clock-repair-same-deadline"


def inspect(path,info,frame,seal):
    """Only an entirely unread inbox and cleanly stopped computation qualify."""
    from . import period_span as span
    carry=info["carry"]
    folder=private(path.parent/("span-"+uid(carry["span"])),True)
    record=owner.read(folder/"authority")
    terms=fields(record["terms"],span.KEYS+span.EXTRA+("incident",))
    stop=owner.read(folder/"closed")
    pulse=owner.read(path/"pulse")
    m=frame["mail"]
    s=frame["summary"]
    phase=s["phase"]
    require(terms["schema"]==span.REVIEW and terms["allow"]==span.RESUME and
            terms["wide"] is True and terms["flash_output"]==FLASH_LONG and
            terms["id"]==carry["span"] and carry["block"]==stop["blocks"]==1 and
            "inbox_start" not in carry and terms["generation"]==info["previous"] and
            terms["previous"]==carry["previous"] and terms["guard"]==info["original_guard"] and
            terms["until"]==carry["until"]==stop["until"] and
            hashed(terms)==record["stamp"]==carry["authority"] and
            record["started"]<=info["start"]<=stop["ended"]<terms["until"] and
            0<terms["until"]-record["started"]<=span.MAXIMUM and
            info["start"]-carry["origin"]>=10800 and
            0<info["end"]-info["start"]<=10800 and info["end"]<=terms["until"] and
            info["authority"]["id"]==s["grant"]==frame["grant"]==pulse["grant"] and
            seal["generation"]==info["previous"]+1 and frame["digest"]==seal["digest"] and
            frame["epoch"]==s["epoch"]==seal["epoch"] and
            phase==seal["reason"]==stop["reason"] and phase in ("drain","rounds","budget") and
            seal["ok"] is stop["ok"] is False and seal["replay_matches"] and
            seal["stopped"] and stop["stopped"] and not seal.get("recovered") and
            not seal["automatic_resume"] and not stop["automatic_resume"] and
            not any(seal["pending"].values()) and "recovery" not in frame and
            not frame["report"]["pending"] and not seal["failures"] and
            s["started"]==s["ended"] and not s["role"] and
            not any(s[k] for k in ("unanswered","mailbox","tools","queued","inflight","computing","failures"))
            and not period_service.held(path/"grant")
            and not any(os.path.lexists(path/x) for x in ("stage","owner-revoked","halt","returned"))
            and not os.path.lexists(folder/"halt"),"inbox_review")
    for d in (folder,path):
        require(os.path.lexists(d/"drain") is (phase=="drain") and
                (phase!="drain" or private(d/"drain").stat().st_size==0),"inbox_drain")
    require(seal["mail"]==m and m["fault"] is True and m["unknown"] is False and
            m["polls"]>0 and m["proof"]==hashed({}) and
            not any(m[k] for k in ("received","sent","attempts","simulated")) and
            pulse["done"] and pulse["mail"]==dict(polls=m["polls"],received=0,last_poll=0,
                                                    fault=True,unknown=False) and
            not any(path.glob("mail-attempt-*")),"inbox_ambiguous")
    parent=private(path.parent/("v2-"+uid(carry["previous"])),True)
    prior,ledger=owner.receipts(parent)
    period_review.linked(parent,prior,ledger,owner.read(parent/"sealed"),info)
    return terms,hashed([record,stop,info,frame,seal,pulse])


def evidence(base,report,now):
    path=private(base/("v2-"+uid(report["last_grant"])),True)
    info,frame=owner.receipts(path)
    seal=owner.read(path/"sealed")
    terms,proof=inspect(path,info,frame,seal)
    require(report["ready"] and report["epoch"]==seal["epoch"] and
            report["generation"]==seal["generation"] and report["continuity_digest"]==seal["digest"]
            and report["guard_digest"]==terms["guard"] and
            owner.read(base/("span-"+terms["id"])/"closed")["ended"]<=now<terms["until"],
            "inbox_epoch")
    return terms,proof,info["start"]


def linked(path,info,frame,seal,child):
    """Read-only verifier for the observation site, never for starting a process."""
    from . import period_span as span
    prior,proof=inspect(path,info,frame,seal)
    carry=child["carry"]
    folder=private(path.parent/("span-"+uid(carry["span"])),True)
    auth=owner.read(folder/"authority")
    terms=fields(auth["terms"],span.KEYS+span.EXTRA+("window",))
    g=Grant.load(child["authority"])
    require(terms["schema"]==SCHEMA and terms["allow"]==ALLOW and terms["window"]==proof and
            terms["id"]==carry["span"] and terms["predecessor_span"]==prior["id"]!=terms["id"]
            and carry["block"]==1 and carry["inbox_start"]==info["start"] and
            terms["previous"]==carry["previous"]==frame["grant"] and
            terms["generation"]==child["previous"]==seal["generation"] and
            terms["prefix"]==seal["compatibility"]["prefix"]["sha256"] and
            child["previous_digest"]==seal["digest"] and
            all(child[k]==info[k] for k in ("root","instance","original_guard")) and
            auth["stamp"]==carry["authority"]==hashed(terms) and
            auth["started"]<=child["start"]<child["end"]<=terms["until"]==carry["until"]
            and g.purpose=="private" and g.paired_dm and g.terra_spent==terms["terra_spent"]
            and g.flash_paid_micro==terms["paid_micro_cny"] and g.initiative_limit==terms["initiatives"]
            and g.backends["deepseek"].max_output==terms["flash_output"]
            and all(terms[k]==prior[k] for k in ("guard","study","export","material","target","max_output",
                      "terra_limit","peak_micro_cny","until","flash_output","wide")),"inbox_history")
    return True


def window_terms(record,span):
    t=record["terms"]
    return fields(t,span.KEYS+span.EXTRA+("window",)+
                  (("withdrawal",) if t.get("schema")==period_queue.SCHEMA else ()),("context",))


def _closed(base,report,now,*,supervised=False,expired=False):
    """Manual handoff after a clean drain. A time extension requires a fresh /5.

    Follow actual ancestry back to the reviewed clock fault. Neither a halt
    nor a partially processed message can qualify as a planned drain.
    """
    from . import period_span as span
    grant=uid(report["last_grant"])
    path=private(base/("v2-"+grant),True)
    info,frame=owner.receipts(path)
    seal=owner.read(path/"sealed")
    carry=info["carry"]
    summary=frame["summary"]
    folder=private(base/("span-"+uid(carry["span"])),True)
    auth=owner.read(folder/"authority")
    obj=window_terms(auth,span)
    end=owner.read(folder/"closed")
    queued=not seal["ok"] and not expired and not supervised and bool(report.get("queue_review"))
    if queued:
        require(period_queue.verify(path,info,frame,seal,report["queue_review"]),"queue_review")
    else:
        require(seal["ok"] and end["ok"] and not summary["failures"]
                and seal["reason"]==end["reason"]==summary["phase"]=="drain","not_drained")
    require(report["ready"] and report["epoch"]==seal["epoch"] and
            report["generation"]==seal["generation"]==info["previous"]+1 and
            report["continuity_digest"]==frame["digest"]==seal["digest"] and
            report["guard_digest"]==obj["guard"]==info["original_guard"] and
            obj["id"]==carry["span"] and obj["generation"]+carry["block"]==seal["generation"] and
            auth["stamp"]==hashed(obj)==carry["authority"] and
            obj["until"]==carry["until"]==end["until"] and end["blocks"]==carry["block"] and
            auth["started"]<=info["start"]<=end["ended"]<=now and end["ended"]<obj["until"] and
            (supervised and obj["schema"]==SCHEMA and now<obj["until"]+span.MAX_EXTENSION
             or not supervised and (now>=obj["until"]) is expired) and
            0<obj["until"]-auth["started"]<=span.MAXIMUM and
            seal["stopped"] and end["stopped"] and
            not end["automatic_resume"] and not seal["automatic_resume"] and seal["replay_matches"]
            and not seal.get("recovered") and "recovery" not in frame and not frame["report"]["pending"]
            and not any(seal["pending"].values()) and seal["mail"]==frame["mail"]
            and not frame["mail"]["unknown"] and not frame["mail"]["fault"] and
            summary["grant"]==grant and summary["started"]==summary["ended"]
            and not any(summary[k] for k in ("unanswered","mailbox","tools","queued","inflight","computing"))
            and not period_service.held(path/"grant") and
            all(private(d/"drain").stat().st_size==0 and not os.path.lexists(d/"halt") for d in (path,folder))
            and not any(os.path.lexists(path/k) for k in ("stage","owner-revoked","returned")),
            "not_drained")
    cursor=obj
    while True:
        past=private(base/("v2-"+uid(cursor["previous"])),True)
        plan,ledger=owner.receipts(past)
        stamp=owner.read(past/"sealed")
        require(plan["previous"]+1==cursor["generation"]==stamp["generation"]
                and plan["original_guard"]==cursor["guard"] and
                plan["carry"]["span"]==cursor["predecessor_span"] and
                (cursor["schema"]==span.OBSERVE or plan["carry"]["until"]==cursor["until"]) and
                carry["origin"]==plan["carry"]["origin"],"maintenance_clock")
        if cursor["schema"]==SCHEMA:
            require(cursor["allow"]==ALLOW and plan["start"]==carry["inbox_start"],"maintenance_clock")
            ancestor,proof=inspect(past,plan,ledger,stamp)
            require(proof==obj["window"],"maintenance_clock")
            return obj,ancestor["incident"],carry["inbox_start"]
        if cursor["schema"]==period_queue.SCHEMA:
            require(period_queue.verify(past,plan,ledger,stamp,cursor["withdrawal"]),"queue_history")
        else:
            require(cursor["schema"] in (span.SUCCESSOR,span.OBSERVE)
                    and stamp["ok"] and stamp["reason"]=="drain","maintenance_clock")
        require(
                plan["carry"]["inbox_start"]==carry["inbox_start"],"maintenance_clock")
        old=private(base/("span-"+uid(cursor["predecessor_span"])),True)
        record=owner.read(old/"authority")
        previous=window_terms(record,span)
        require(hashed(previous)==record["stamp"]==plan["carry"]["authority"]
                and previous["id"]==cursor["predecessor_span"] and
                previous["generation"]<cursor["generation"] and span.window_scope(cursor,previous)
                and previous["until"]==plan["carry"]["until"] and
                all(previous[k]==cursor[k] for k in ("guard","study","export","material","target","max_output",
                         "terra_limit","peak_micro_cny","flash_output","wide","window")),"maintenance_clock")
        cursor=previous



def maintenance(base,report,now,*,supervised=False):
    return _closed(base,report,now,supervised=supervised)


def archived(base,report,now):
    """Read a clean, expired predecessor only. Cannot grant a successor."""
    return _closed(base,report,now,expired=True)
