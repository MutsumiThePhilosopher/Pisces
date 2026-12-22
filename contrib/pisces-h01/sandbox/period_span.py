"""One non-renewing foreground authorization with immutable accounting blocks.

No timer, restart mechanism, credential files, or provider RPC lives here.
The existing slot lock is held for the entire span. Each sealed controller
has at most 180 single-use sandboxes and releases all providers on exit.
"""
from __future__ import annotations

from dataclasses import dataclass,replace
import os
import runpy
import time

from pisces_h01 import limits
from pisces_h01.codec import fields,hashed,key,millis,parse,require,uid
from pisces_h01.config import private
from pisces_h01.continuity.journal import integer
from pisces_h01.continuity.policy import (Grant,MIXED,TERRA_TOTAL,TERRA_HOLD,EXTENDED_MICRO,
                                             FLASH_OUTPUT,FLASH_LONG,OWL)
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.policy import UNLIMITED,selected,window as token_window
from . import period_grant,period_pair,period_status,period_service,period_review,period_window,period_queue,period_crossed,period_terminal,period_late
from .native import BASE
from . import period_refresh as refresh
from . import period_resume as resume
from . import period_read_resume as public_read

SCHEMA="pisces.paired.until/1"
WINDOW_SCHEMA="pisces.paired.until/7"
INITIAL=(SCHEMA,WINDOW_SCHEMA)
ALLOW="one-foreground-span-with-original-identity"
KEYS=("schema","id","guard","prefix","generation","previous","study","until","export",
      "allow","material","target","max_output","terra_limit","peak_micro_cny",
      "terra_spent","paid_micro_cny","initiatives")
SUCCESSOR="pisces.paired.until/2"
FOLLOW="one-drained-span-successor-with-same-deadline"
# Explicit operator input only. A maintenance grant can never extend a clock.
OBSERVE="pisces.paired.until/5"
SUPERVISED="one-supervised-extension-original-total-budgets"
MAX_EXTENSION=3*3600
REVIEW="pisces.paired.until/3"
RESUME="one-manual-handoff-after-verified-stage-refusal"
EXTRA=("predecessor_span","flash_output","wide")
MINIMUM=limits.admission(300)+30
MAXIMUM=16*3600


@dataclass(frozen=True)
class Meter:
    terra: int=0
    flash: int=0
    groups: int=0
    submitted: int=0
    unsubmitted: int=0
    rounds: int=0
    flash_calls: int=0

    def add(self,entries,groups,rounds,local,*,unlimited=False,isolated=None):
        tokens,cash,ds,sent,empty=0,0,0,0,integer(local,0,2)
        for x in entries:
            if isolated is not None and x["id"]==isolated:
                require(not x["resolved"] and not x["withdrawn"] and x["provider"]=="codex"
                        and x["sample"]["state"]=="unknown" and x["sample"]["in_tok"] is None
                        and x["sample"]["out_tok"] is None,"hold_usage")
                tokens+=TERRA_HOLD
                sent+=1
                isolated=None
                continue
            require(x["resolved"],"unknown_usage")
            if x["withdrawn"]:
                empty+=1
                continue
            sent+=1
            use=x["sample"]
            a=integer(use["in_tok"],1)
            b=integer(use["out_tok"],1)
            if x["provider"]=="codex":
                tokens+=a+b
            else:
                require(x["provider"]=="deepseek","unknown_route")
                cash+=integer(x["charge"],0,x["held"])
                ds+=1
        require(isolated is None,"hold_missing")
        return Meter(self.terra+tokens,self.flash+cash,self.groups+integer(groups,0,sent if unlimited else 3),
                     self.submitted+sent,self.unsubmitted+empty,self.rounds+integer(rounds,0,36),
                     self.flash_calls+ds)

    def room(self,output=FLASH_OUTPUT,*,target=None):
        flash=companion(1,"private",money=True,extended=True,output=output,target=target)
        return self.terra+TERRA_HOLD<=TERRA_TOTAL and (
            self.flash+flash.price(flash.max_input,flash.max_output)<=EXTENDED_MICRO)

    def terms(self,*,unlimited=False):
        return dict(terra_spent=self.terra,paid_micro_cny=self.flash,
                    initiatives=UNLIMITED if unlimited else 3-integer(self.groups,0,3))


def account(base,guard,report,*,review=None,window=None,checkpoints=None):
    """Recompute the complete authorization chain from host-side sealed receipts."""
    from . import managed_period as owner
    instance=guard["instance"]
    ident=uid(report["last_grant"])
    tail=report["continuity_digest"]
    generation=report["generation"]
    seen=set()
    balance=Meter()
    template=None
    reviewed=clock_checked=queue_checked=False
    child=None
    while ident:
        require(ident not in seen and generation>0,"ancestry")
        seen.add(ident)
        if checkpoints is not None:
            # Number of metered units strictly after this seal.
            checkpoints[ident]=balance
        path=private(base/("v2-"+ident),True)
        info,frame=owner.receipts(path)
        g=Grant.load(info["authority"])
        stamp=owner.read(path/"sealed")
        mail_fault=frame["mail"]["fault"]
        isolated=None
        read_reviewed=False
        if not stamp["ok"] and mail_fault:
            require(window and not clock_checked,"closed_history")
            terms,proof=period_window.inspect(path,info,frame,stamp)
            require(window==proof and terms["incident"]==review,"inbox_history")
            clock_checked=True
        elif not stamp["ok"] and stamp["reason"]==period_late.PHASE:
            require(window and period_late.verify(path,info,frame,stamp),"feedback_history")
        elif not stamp["ok"] and g.managed_image and (
                stamp["reason"] in ("segment_failed",resume.PHASE) or public_read.parent_seal(stamp)):
            require(window and (period_crossed.linked(path,info,frame,stamp,child) if child else
                    period_terminal.verify(path,info,frame,stamp,report["terminal_review"])
                    if report.get("terminal_review") else
                    period_crossed.verify(path,info,frame,stamp,report.get("crossed_review"))),
                    "crossing_history")
            if stamp["reason"]==resume.PHASE:
                require(stamp["pending"]==resume.PENDING and len(frame["report"]["pending"])==1,
                        "hold_pending")
                isolated=uid(frame["report"]["pending"][0])
            elif stamp["reason"]==public_read.PHASE:
                # Only an acknowledged web action may remain. Compute must fully settle.
                read_reviewed=public_read.parent_seal(stamp)
        elif not stamp["ok"] and os.path.lexists(path/"drain"):
            require(window and not queue_checked and
                    (period_queue.linked(path,info,frame,stamp,child) if child else
                     period_queue.verify(path,info,frame,stamp,report.get("queue_review"))),
                    "queue_history")
            queue_checked=True
        elif not stamp["ok"]:
            require(review and not reviewed and period_review.verify(path,info,frame,stamp,review),
                    "closed_history")
            reviewed=True
        require(not period_service.held(path/"grant") and not (path/"returned").exists()
                and g.id==ident and g.purpose=="private" and g.paired_dm and
                g.primary=="codex" and g.profiles[0].model==period_grant.LIVE and
                g.profiles[0].domains==period_grant.PRIVATE and
                stamp["generation"]==generation==info["previous"]+1 and
                info["instance"]==instance and info["root"]==report["root"]==stamp["root"] and
                info["original_guard"]==hashed(guard)==report["guard_digest"] and
                stamp["digest"]==frame["digest"]==tail and stamp["stopped"]
                and stamp["replay_matches"] and not stamp["automatic_resume"]
                and (isolated or read_reviewed or not any(stamp["pending"].values())) and
                not frame["mail"]["unknown"] and (not mail_fault or not stamp["ok"]) and
                (isolated or not frame["report"]["pending"]),"closed_history")
        if template is None:
            require(stamp["compatibility"]["prefix"]==report["prefix"],"history_prefix")
            template=(g,info)
        rows=list(period_status.usage_rows(path,g))
        for row in rows:
            if not row["withdrawn"] and row["id"]!=isolated:
                r=owner.read(path/("receipt-%03d"%row["ordinal"]))
                require((r.get("retries")==0 or row["provider"]=="deepseek"
                         and r["calls"]==1 and r["retries"] is None) and
                        r["harness_end"] and r["remote_end"],"history_meter")
        attempts=(owner.read(x) for x in path.glob("mail-attempt-*"))
        groups={uid(x["request"]) for x in attempts if x["purpose"]=="share"}
        mark=frame.get("recovery",{})
        local=mark.get("local_slots",0)-int(bool(mark.get("outer")))
        if g.initiative_limit==UNLIMITED:
            require(groups <= {r["id"] for r in rows if not r["withdrawn"]},"initiative_receipts")
        balance=balance.add(rows,len(groups),frame["summary"]["started"],local,
                            unlimited=g.initiative_limit==UNLIMITED,isolated=isolated)
        carry=info.get("carry",{})
        if carry.get("block")==1 and "span" in carry:
            # The paid exercises precede this first block. Later blocks must
            # carry the debit without charging it a second time.
            folder=private(base/("span-"+uid(carry["span"])),True)
            record=owner.read(folder/"authority")
            terms=record["terms"]
            if refresh.required(terms) or "study_debit" in carry:
                require(record["stamp"]==carry["authority"]==hashed(terms)
                        and terms["id"]==carry["span"] and terms["previous"]==carry["previous"]
                        and refresh.fee(terms)==integer(carry.get("study_debit"),1),"study_carry")
                balance=refresh.charged(balance,terms)
        generation-=1
        tail=info["previous_digest"]
        if "carry" not in info:
            require(g.policy_version=="compat.2","history_gap")
            break
        child=info
        ident=uid(info["carry"]["previous"])
    require(reviewed is (review is not None) and clock_checked is (window is not None),
            "incident_not_in_history")
    return balance,template


def prior_span(base,info,now,*,review=None):
    """Only a drained first span or its specifically reviewed, closed refusal."""
    from . import managed_period as owner
    carry=info["carry"]
    path=private(base/("span-"+uid(carry["span"])),True)
    grant=private(base/("v2-"+uid(info["authority"]["id"])),True)
    record=owner.read(path/"authority")
    terms=fields(record["terms"],KEYS,("context",))
    stop=owner.read(path/"closed")
    sealed=owner.read(grant/"sealed")
    frame=owner.read(grant/"drained")
    summary=frame["summary"]
    if review is None:
        require(summary["phase"]=="drain" and summary["grant"]==info["authority"]["id"]
                and not any(summary[k] for k in ("unanswered","mailbox","tools","queued","inflight","failures"))
                and not frame["mail"]["fault"] and not frame["mail"]["unknown"]
                and not frame["report"]["pending"],"drain_pending")
        require(stop["ok"] and stop["reason"]==sealed["reason"]=="drain" and
                all(private(d/"drain").stat().st_size==0 for d in (path,grant)),"not_drained")
    else:
        require(period_review.verify(grant,info,frame,sealed,review) and stop["ok"] is False
                and stop["reason"]==sealed["reason"] and not os.path.lexists(path/"drain"),
                "unreviewed_failure")
    require(terms["schema"] in INITIAL and terms["allow"]==ALLOW and
            terms["guard"]==info["original_guard"] and terms["id"]==carry["span"]
            and terms["generation"]+carry["block"]-1==info["previous"]
            and record["stamp"]==carry["authority"]==hashed(terms)
            and terms["until"]==carry["until"]==stop["until"] and
            record["started"]<=info["start"]<=stop["ended"]<=now<terms["until"]
            and 0<terms["until"]-record["started"]<=MAXIMUM
            and stop["blocks"]==carry["block"] and stop["stopped"] and not stop["automatic_resume"]
            and not sealed.get("recovered") and not os.path.lexists(grant/"owner-revoked")
            and not any(os.path.lexists(d/"halt") for d in (path,grant)),"not_drained")
    return terms


def window_scope(obj, prior):
    """Authorize at most one bounded extension at the drained /4 handoff."""
    if obj["schema"]==OBSERVE:
        return (obj["allow"]==SUPERVISED and prior["schema"]==period_window.SCHEMA
                and prior["allow"]==period_window.ALLOW and
                prior["until"]<integer(obj["until"],1)<=prior["until"]+MAX_EXTENSION)
    if obj["schema"]==period_queue.SCHEMA:
        return (obj["allow"]==period_queue.ALLOW and
                (prior["schema"],prior["allow"]) in ((SUCCESSOR,FOLLOW),(OBSERVE,SUPERVISED)) and
                obj["until"]==prior["until"] and not prior.get("withdrawal"))
    return (obj["schema"]==SUCCESSOR and obj["allow"]==FOLLOW and
            (prior["schema"],prior["allow"]) in ((period_window.SCHEMA,period_window.ALLOW),
                 (SUCCESSOR,FOLLOW),(OBSERVE,SUPERVISED),(period_queue.SCHEMA,period_queue.ALLOW))
            and obj["until"]==prior["until"])


def requested_window(obj):
    from pisces_h01 import meter
    default=dict(schema=meter.VERSION) if obj.get("schema")==WINDOW_SCHEMA else None
    spec=obj.get("context",default)
    if type(spec) is dict and {"terra_target_tokens","terra_verified_tokens"}&spec.keys():
        from . import period_epoch
        require(obj.get("schema") in period_epoch.SCHEMAS,"context_profile")
        spec=dict(spec)
        confirmed=spec.pop("terra_verified_tokens",None)
        configured=spec.pop("terra_target_tokens",None)
        target=selected(spec)
        source=obj["context"]
        if "terra_target_tokens" in source:
            require(type(configured) is int and configured in meter.TERRA_PROFILES and target==meter.TARGET,
                    "terra_target")
        if "terra_verified_tokens" in source:
            require(type(confirmed) is int and confirmed in (*meter.TARGETS,*meter.TERRA_PROFILES)
                    and confirmed<=(configured or target),"terra_window")
        return target
    return selected(spec)


def terra_target(obj):
    return (obj.get("context") or {}).get("terra_target_tokens",requested_window(obj))


def terra_bound(obj):
    """A lower evidenced working size, never a claim about the vendor maximum."""
    requested_window(obj)
    return (obj.get("context") or {}).get("terra_verified_tokens")


def bind(obj,report,template,balance,now,target,*,ancestor=None,window=None):
    prior,info=template
    requested=requested_window(obj)
    if "context" in obj:
        require(requested is not None,"context_profile")
    if prior.native_history:
        require(requested is not None,"new_context_required")
    carry=info["carry"]
    successor=prior.terra_spent is not None
    incident=obj.get("schema")==REVIEW
    repair=obj.get("schema")==period_window.SCHEMA
    queue=obj.get("schema")==period_queue.SCHEMA
    maintenance=(queue or obj.get("schema") in (SUCCESSOR,OBSERVE)) and "window" in obj
    require(queue is bool(report.get("queue_review")),"queue_authority")
    if maintenance:
        fields(obj,KEYS+EXTRA+("window",)+(("withdrawal",) if queue else ()),("context",))
        if queue:
            finding=fields(obj["withdrawal"],period_queue.KEYS)
            require(finding==report["queue_review"] and finding["schema"]==period_queue.PROOF and
                    finding["grant"]==prior.id and finding["state"]==report["continuity_digest"]
                    and finding["epoch"]==report["epoch"],"queue_authority")
        require(successor and ancestor and window and obj["window"]==window==ancestor.get("window")
                and window_scope(obj,ancestor) and obj["wide"] is ancestor["wide"] is True and
                obj["flash_output"]==ancestor["flash_output"]==FLASH_LONG,"maintenance_binding")
    elif repair:
        fields(obj,KEYS+EXTRA+("window",),("context",))
        require(successor and ancestor and window and obj["window"]==window
                and obj["allow"]==period_window.ALLOW and ancestor["schema"]==REVIEW and
                ancestor["allow"]==RESUME and obj["wide"] is ancestor["wide"] is True and
                obj["flash_output"]==ancestor["flash_output"]==FLASH_LONG,"inbox_binding")
    else:
        require(window is None,"inbox_binding")
        fields(obj,KEYS+EXTRA+("incident",) if incident else KEYS+EXTRA if successor else KEYS,("context",))
    if incident:
        finding=fields(obj["incident"],period_review.KEYS)
        require(successor and obj["allow"]==RESUME and finding==report.get("fault_review")
                and finding["schema"]==period_review.SCHEMA and finding["grant"]==prior.id
                and finding["state"]==report["continuity_digest"] and finding["epoch"]==report["epoch"],
                "incident_binding")
    if successor:
        require(ancestor and (repair or maintenance or (incident or obj["schema"]==SUCCESSOR and obj["allow"]==FOLLOW)
                and ancestor["schema"] in INITIAL and ancestor["allow"]==ALLOW)
                and hashed(ancestor)==carry["authority"]
                and obj["id"]!=uid(obj["predecessor_span"])==ancestor["id"]==carry["span"]
                and ancestor["until"]==carry["until"] and (maintenance or obj["until"]==ancestor["until"])
                and type(obj["wide"]) is bool and obj["wide"] is report["wide_archive"]
                and all(obj[k]==ancestor[k] for k in ("guard","study","export","material",
                        "target","max_output","terra_limit","peak_micro_cny"))
                and balance.terra>=prior.terra_spent>=ancestor["terra_spent"]
                and balance.flash>=prior.flash_paid_micro>=ancestor["paid_micro_cny"]
                and obj["initiatives"]<=prior.initiative_limit<=ancestor["initiatives"]
                and prior.backends["deepseek"].max_output==(FLASH_LONG if repair or maintenance else FLASH_OUTPUT)
                and integer(obj["flash_output"],1,FLASH_LONG) in (FLASH_OUTPUT,FLASH_LONG)
                and (obj["flash_output"]==FLASH_OUTPUT or obj["max_output"]==FLASH_LONG),
                "successor_scope")
    else:
        require(obj["schema"] in INITIAL and obj["allow"]==ALLOW and ancestor is None,"span_scope")
    require(uid(obj["id"])!=prior.id
            and obj["previous"]==prior.id==report["last_grant"] and
            obj["guard"]==report["guard_digest"] and obj["prefix"]==report["prefix"]["sha256"]
            and integer(obj["generation"],1)==report["generation"] and report["ready"] and
            report["personal"] and report["owner"]=="continuity" and report["remaining_snapshots"]>0
            and prior.policy_version==MIXED and prior.purpose=="private" and prior.paired_dm and
            prior.rest_ms==300000 and not prior.web_reads and prior.flash_paid_micro is not None
            and prior.inactivity_ms==300000 and prior.ordinary_inactivity_ms==63000
            and prior.effort=="max" and prior.ordinary_effort=="high" and prior.ordinary_receive==2048
            and prior.receive==integer(obj["max_output"],1,limits.SHARED_OUTPUT)
            and obj["export"]==carry["export"]==period_pair.EXPORT
            and obj["study"]==carry["study"] and obj["material"]==carry["material"]==period_pair.DISPLAY
            and obj["target"]==carry["target"]==target and obj["terra_limit"]==TERRA_TOTAL
            and obj["peak_micro_cny"]==EXTENDED_MICRO and balance.room(obj.get("flash_output",FLASH_OUTPUT),target=requested) and
            all(integer(obj[k])==v for k,v in balance.terms().items()),"span_scope")
    integer(obj["until"],now+MINIMUM,now+MAXIMUM)
    return hashed(obj)


def verified_terra(profile,limit):
    if limit is None:
        return profile
    from pisces_h01 import meter
    require(profile.provider=="codex" and type(limit) is int and limit in (*meter.TARGETS,*meter.TERRA_PROFILES) and
            profile.target and limit<=profile.target,"terra_window")
    return replace(profile,verified_window_tokens=limit)


def next_grant(prior,balance,ident,start,end,controls,*,live,output=None,target=None,owl=None,
               terra_verified=None,terra_target_tokens=None,agency=None,unlimited=False):
    if output is None:
        output=prior.backends["deepseek"].max_output
    require(type(unlimited) is bool and (not unlimited or owl==OWL)
            and balance.room(output,target=target) and 0<=balance.groups and (unlimited or balance.groups<=3) and
            MINIMUM<=end-start<=controls.shared_seconds and controls.rest_seconds==300,
            "insufficient_span")
    calls=controls.shared_requests
    receive=prior.receive
    if output==limits.PAIRED_OUTPUT:
        from pisces_h01.meter import TARGET
        require(owl==OWL and prior.managed_image and target==TARGET and
                prior.receive in (FLASH_LONG,limits.PAIRED_OUTPUT),"paired_output")
        receive=limits.PAIRED_OUTPUT
    b=replace(prior.profiles[0],limit=calls,max_output=(
        receive if output==limits.PAIRED_OUTPUT else prior.profiles[0].max_output))
    flash=companion(calls,prior.purpose,live=live,money=True,extended=True,output=output,target=target)
    if terra_target_tokens is not None:
        from pisces_h01 import meter
        require(terra_target_tokens==target or
                (target==meter.TARGET and terra_target_tokens in meter.TERRA_PROFILES),"terra_target")
    if target:
        b=token_window(b,terra_target_tokens or target)
    b=verified_terra(b,terra_verified)
    schedule=prior.scheduling.window(target) if target else prior.scheduling
    require(owl is None or owl==OWL and target==524288,"owl_authority")
    from .period_epoch import EVENTS, UNIFIED, JOINED
    require(agency is None or agency in (UNIFIED, EVENTS, JOINED) and owl==OWL,"agency_authority")
    joined=agency==JOINED
    events=joined or agency==EVENTS
    schedule=replace(schedule,image_cognition=owl==OWL,shared_mind=agency==UNIFIED or joined,
                     unified_agency=agency==UNIFIED,common_projection=joined,
                     h02_dynamics=joined,measured_routing=joined)
    return replace(prior,scheduling=schedule,id=uid(ident),until_ms=(end-limits.COMMIT_SECONDS)*1000,
             event_dm=events, followups=False if events else prior.followups,
             coalesce_ms=0 if events else prior.coalesce_ms,
             duration_ms=(end-start-limits.COMMIT_SECONDS)*1000,calls=calls,
             profiles=(b,flash),receive=receive,rounds=controls.shared_rounds,
             initiative_limit=balance.terms(unlimited=unlimited)["initiatives"],
             flash_paid_micro=balance.flash,terra_spent=balance.terra)


def check_reading(base,guard,terms,funded):
    if "reading" in terms:
        from . import originals
        require(funded and terms.get("owl")==OWL, "source_scope")
        return originals.verify(base,guard,terms["reading"])


class Span:
    def __init__(self,base,guard,report,raw):
        from . import deep_trial,managed_period as owner,period_observer,period_epoch
        require(not os.geteuid() and period_service.parent(base,guard),"operator_only")
        self.obj=o=fields(parse(raw,2048),KEYS,EXTRA+("incident","window","withdrawal","context","pair","funding","owl","reviewed","reading","refresh","agency"))
        refresh.fee(o)
        self.review=self.window=ancestor=None
        self.inbox_start=self.start=millis()//1000
        self.funded=o["schema"] in period_epoch.SCHEMAS
        require("agency" not in o or self.funded,"agency_authority")
        self.terminal=report.get("terminal_review")
        require(self.funded or not self.terminal,"unexpected_review")
        self.crossing=report.get("crossed_review")
        require(self.funded or ("reviewed" not in o and not self.crossing),"unexpected_review")
        if self.funded:
            book,template=period_epoch.reconcile(base,guard,report,self.start)
            self.review,self.window=book.review,book.window
            self.stamp,self.balance,self.inbox_start=period_epoch.bind(
                o,report,template,book,self.start,period_observer.audience(),period_epoch.pairing(guard["instance"]))
            self.prior,info=template
            self.origin=self.inbox_start
            self.isolated=book.isolated_tokens+(TERRA_HOLD if resume.explicit(o) else 0)
            prior_spent=book.spent(o) if refresh.required(o) else self.balance
            self.opening=period_epoch.before(book.total,prior_spent)
        elif o["schema"]==period_window.SCHEMA:
            ancestor,self.window,self.inbox_start=period_window.evidence(base,report,self.start)
            self.review=ancestor["incident"]
        elif o["schema"] in (SUCCESSOR,OBSERVE,period_queue.SCHEMA) and "window" in o:
            ancestor,self.review,self.inbox_start=period_window.maintenance(
                base,report,self.start,supervised=o["schema"]==OBSERVE)
            require(o["until"]-self.inbox_start<=MAXIMUM,"inbox_clock")
            self.window=ancestor["window"]
        elif o["schema"]==REVIEW:
            self.review=report.get("fault_review")
            require(self.review and self.review==o.get("incident") and o["allow"]==RESUME,
                    "incident_binding")
        if not self.funded:
            require("funding" not in o and "pair" not in o and "owl" not in o,"unexpected_funding")
            self.balance,template=account(base,guard,report,review=self.review,window=self.window)
            self.prior,info=template
            self.origin=info["carry"]["origin"]
            if ancestor is None and self.prior.terra_spent is not None:
                ancestor=prior_span(base,info,self.start,review=self.review)
            self.stamp=bind(o,report,template,self.balance,self.start,period_observer.audience(),
                            ancestor=ancestor,window=self.window)
        check_reading(base,guard,o,self.funded)
        self.output=o.get("flash_output",FLASH_OUTPUT)
        self.deadline=time.monotonic()+o["until"]-time.time()
        self._expired=False
        proof=private(private(deep_trial.ROOT,True)/uid(o["study"]),True)
        period_pair.passed(owner.read(proof/"report"),o["study"],millis())
        require(runpy.run_path(str(BASE/"admin/deepseek-key"))["status"](),"credential_absent")
        self.folder=base/("span-"+o["id"])
        self.index=0
        self.previous_feedback=None
        require(not os.path.lexists(self.folder),"span_used")

    def reviewed_parent(self,report,stamp):
        """Only the immediately preceding failed seal can cross this one boundary."""
        terminal=getattr(self,"terminal",None)
        proof=terminal or getattr(self,"crossing",None)
        if stamp.get("reason")==period_late.PHASE:
            from . import managed_period as owner, period_epoch
            if not (not proof and getattr(self,"funded",False) and self.index==0
                  and period_epoch.continuation(self.obj,period_late.PHASE)
                  and self.stamp==hashed(self.obj) and stamp.get("recovered") and stamp["stopped"]
                  and self.obj["previous"]==self.prior.id==report["last_grant"]
                  and self.obj["generation"]==report["generation"]==stamp["generation"]
                  and report["continuity_digest"]==stamp["digest"]):
                return False
            path=private(self.folder.parent/("v2-"+uid(self.prior.id)),True)
            info,frame=owner.receipts(path)
            return period_late.verify(path,info,frame,stamp)
        if proof:
            if terminal and terminal.get("schema")==public_read.PROOF:
                return bool(self.funded and self.index==0 and not self.crossing
                    and public_read.eligible(report,self.obj) and terminal==report.get("terminal_review")
                    and self.stamp==hashed(self.obj) and self.prior.id==terminal["grant"]
                    and public_read.parent_seal(stamp) and stamp["digest"]==terminal["state"])
            if terminal and terminal.get("schema")==resume.PROOF:
                return bool(self.funded and self.index==0 and resume.eligible(report,self.obj)
                    and terminal==report.get("terminal_review") and not self.crossing
                    and self.stamp==hashed(self.obj) and self.obj["previous"]==self.prior.id==terminal["grant"]
                    and report["generation"]==stamp["generation"] and terminal["state"]==stamp["digest"]
                    and stamp["ok"] is False and stamp["reason"]==resume.PHASE and stamp["stopped"]
                    and stamp["replay_matches"] and not stamp["automatic_resume"]
                    and stamp["pending"]==resume.PENDING)
            allowed=(period_terminal.matches(self.obj,terminal) and terminal==report.get("terminal_review")
                     and not report.get("crossed_review") if terminal else
                     self.obj["allow"]==period_crossed.ALLOW and proof==report.get("crossed_review"))
            return bool(self.funded and self.index==0 and allowed
                  and self.stamp==hashed(self.obj) and self.obj.get("reviewed")==hashed(proof)
                  and self.obj["previous"]==self.prior.id==report["last_grant"]==proof["grant"]
                  and self.obj["generation"]==report["generation"]==stamp["generation"]
                  and proof["state"]==report["continuity_digest"]==stamp["digest"]
                  and stamp["ok"] is False and stamp["reason"]=="segment_failed" and stamp["stopped"]
                  and stamp["replay_matches"] and not stamp["automatic_resume"]
                  and not any(stamp["pending"].values()))
        if getattr(self,"window",None) and self.obj["schema"]==period_queue.SCHEMA:
            if not (self.index==0 and self.obj["allow"]==period_queue.ALLOW and
                    self.obj["withdrawal"]==report.get("queue_review") and self.stamp==hashed(self.obj)
                    and self.obj["previous"]==self.prior.id==report["last_grant"]
                    and self.obj["generation"]==report["generation"]==stamp["generation"]
                    and report["continuity_digest"]==stamp["digest"] and stamp["ok"] is False):
                return False
            return period_window.maintenance(self.folder.parent,report,millis()//1000)[0]["id"]==self.obj["predecessor_span"]
        if getattr(self,"window",None):
            return bool(self.index==0 and self.obj["schema"]==period_window.SCHEMA
                  and self.obj["allow"]==period_window.ALLOW and self.obj["window"]==self.window
                  and hashed(self.obj)==self.stamp and self.obj["previous"]==self.prior.id==report["last_grant"]
                  and self.obj["generation"]==report["generation"]==stamp["generation"]
                  and report["continuity_digest"]==stamp["digest"] and stamp["ok"] is False
                  and period_window.evidence(self.folder.parent,report,millis()//1000)[1]==self.window)
        return bool(self.index==0 and self.review and self.obj.get("incident")==self.review
                and self.review==report.get("fault_review") and self.obj["schema"]==REVIEW
                and self.obj["allow"]==RESUME and hashed(self.obj)==self.stamp
                and self.review["state"]==report["continuity_digest"]==stamp["digest"]
                and self.review["grant"]==report["last_grant"]==self.prior.id
                and self.obj["generation"]==report["generation"]==stamp["generation"]
                and stamp["ok"] is False and stamp["reason"]=="segment_failed"
                and stamp["stopped"] and stamp["replay_matches"] and not stamp["automatic_resume"]
                and not any(stamp["pending"].values()))

    def authorize(self,p,report):
        from .period_observer import audience
        from . import period_epoch
        o=self.obj
        require(p.real and p.info["profile"]==period_grant.LIVE and p.base==self.folder.parent
                and self.prior.id==report["last_grant"] and p.seq==report["generation"] and
                p.seq==o["generation"]+self.index and audience()==o["target"]
                and (report["ready"] or self.index==0 and resume.eligible(report,o))
                and report["remaining_snapshots"] and o["guard"]==hashed(p.info)
                and ("wide" not in o or report["wide_archive"] is o["wide"])
                and (not os.path.lexists(limits.PATH) or
                     p.controls.shared_max_output>=o["max_output"] and p.controls.shared_timeout>=300),
                "span_binding")
        p.span_control=self.folder
        p.span_remaining=self.remaining
        p.until=min(p.until,o["until"])
        p.deadline=min(p.deadline,self.deadline,p.elapsed()+p.until-p.clock())
        require(p.left()>=MINIMUM-1 and not self.stopping(),"span_end")
        ident=key("span-block",o["id"],self.index,report["continuity_digest"])
        require(not os.path.lexists(p.base/("v2-"+ident)),"period_used")
        g=next_grant(self.prior,self.balance,ident,p.started,p.until,p.controls,live=True,output=self.output,
                     target=requested_window(o),owl=o.get("owl"),terra_verified=terra_bound(o),
                     terra_target_tokens=terra_target(o),agency=o.get("agency"),
                     unlimited=period_epoch.unbounded_sharing(o))
        g=period_epoch.cadence.authorize(o,g)
        if g.web_reads:
            from . import web_gate
            require(self.funded and period_epoch.cadence.public(o)
                    and web_gate.grant(p.base,p.info)==web_gate.web.MAX_READS, "public_slot")
        p.limit,p.requests=g.rounds,g.calls
        p.carry=dict(span=o["id"],block=self.index+1,until=o["until"],authority=self.stamp,
                 previous=self.prior.id,monetary=True,study=o["study"],export=period_pair.EXPORT,
                 origin=self.origin,inbox_start=self.inbox_start,prior_requests=self.balance.submitted,prior_unsubmitted=self.balance.unsubmitted,
                 prior_rounds=self.balance.rounds,prior_initiatives=self.balance.groups,
                 prior_flash=self.balance.flash_calls,prior_peak=self.balance.flash,terra_spent=self.balance.terra,
                 material=o["material"],target=o["target"])
        policy=period_epoch.clock_policy(o)
        if policy:
            p.carry["inbox_start"]=period_terminal.inbox_boundary(policy,o,self.start,p.started)
        if not self.index and policy in (resume,public_read):
            require(self.funded and resume.eligible(report,o) and self.terminal==report["terminal_review"],
                    "hold_authority")
            report["isolate"]=o["reviewed"]
        if getattr(self,"isolated",0):
            p.carry["isolated_tokens"]=integer(self.isolated,TERRA_HOLD,g.terra_spent)
        if not self.index and policy is period_terminal.revision:
            require(self.terminal and self.terminal["epoch"]==report["epoch"] and self.funded
                    and g.managed_image and period_terminal.matches(o,self.terminal),"revision_owner")
            report["unanswered"]=p.carry["unanswered"]=uid(self.terminal["incoming"])
        if refresh.required(o):
            p.carry["study_debit"]=refresh.fee(o)
        if not self.index and self.crossing:
            require(self.crossing["epoch"]==report["epoch"] and self.funded and g.managed_image,
                    "crossing_owner")
            report["unanswered"]=p.carry["unanswered"]=uid(self.crossing["incoming"])
        if "owl" in o:
            require(g.managed_image and self.funded,"owl_authority")
            p.carry["owl"]=o["owl"]
        if "agency" in o:
            p.carry["agency"]=o["agency"]
        if "reading" in o:
            from pisces_h01.continuity.policy import private_sources_allowed
            require(private_sources_allowed(g), "source_scope")
            p.carry["reading"]=o["reading"]
        return g

    def recount(self,base,guard,report):
        """Cross a block only after rechecking all receipts, including the old spend."""
        from . import period_epoch
        points={}
        total,(self.prior,_)=account(base,guard,report,review=self.review,window=self.window,
                                    checkpoints=points)
        if self.funded:
            anchor=self.obj["funding"]["anchor"]
            require(anchor in points and period_epoch.before(total,points[anchor])==self.opening,
                    "funding_changed")
            self.balance=points[anchor]
        else:
            self.balance=total

    def stopping(self):
        return any(os.path.lexists(self.folder/x) for x in ("halt","drain"))

    def remaining(self):
        left=min(self.obj["until"]-time.time(),self.deadline-time.monotonic())
        if left<=0:
            self._expired=True
        return min(0,left) if self._expired else left


def advance(public,frame,path):
    """Only a planned block boundary of the same live foreground owner may advance."""
    return (public["ok"] and public["reason"] in ("time_margin","rounds","budget") and
            public["replay_matches"] and public["stopped"] and not public["automatic_resume"]
            and not any(public["pending"].values()) and not public.get("recovered")
            and not frame["summary"]["failures"] and not frame["summary"]["unanswered"]
            and not frame["mail"]["fault"] and not frame["mail"]["unknown"]
            and not any(os.path.lexists(path/x) for x in ("halt","drain","returned")))


def run(slot,base,guard,report,raw,check):
    from . import managed_period as owner,connected
    s=Span(base,guard,report,raw)
    launch=runpy.run_path(str(BASE/"deploy/chatgpt-session"))["launch"]
    while True:
        p=connected.Connected(slot,base,guard,real=True,continuity=owner.Window(
             report,compat=True,paired=True,authority=raw,dual=True,span=s))
        g=p.continuity.grant
        if check:
            return dict(period_pair.describe(g),unified_agency=g.scheduling.unified_agency,event_dm=g.event_dm,
                        research_inbox=g.research_inbox,
                        span_until=s.obj["until"],span_start=s.start,rest_ms=g.rest_ms,
                        terra_spent=s.balance.terra,terra_limit=TERRA_TOTAL,terra_hold=TERRA_HOLD,
                        previous_submitted=s.balance.submitted,previous_unsubmitted=s.balance.unsubmitted)
        if not s.index:
            s.folder.mkdir(mode=0o700)
            authority=dict(stamp=s.stamp,terms=s.obj,started=s.start)
            if s.crossing:
                authority["crossing"]=s.crossing
            if s.terminal:
                authority["terminal"]=s.terminal
            owner.save(s.folder,"authority",authority)
        if s.stopping():
            break
        result=p.run_joined(launch,emit=lambda _:None)
        info,frame=owner.receipts(p.path)
        require(info["carry"]["authority"]==s.stamp and info["carry"]["block"]==s.index+1,
                "span_receipt")
        s.index+=1
        if (not advance(result,frame,p.path) or s.stopping() or s.remaining()<=MINIMUM+30
                or p.seq+1>=p.capacity or p.cause() in ("operator_stop","operator_pause") or
                os.path.lexists(p.control/"drain")):
            break
        report=owner.status(base,guard)
        require(report["last_grant"]==g.id and report["ready"],"span_archive")
        s.recount(base,guard,report)
        if not s.balance.room(s.output,target=requested_window(s.obj)) or s.remaining()<=MINIMUM+10 or s.stopping():
            break
        from .period_echo import capture
        s.previous_feedback=capture(p.path,info,frame,p.continuity.confirmed,p.continuity.pairing)
    final=dict(blocks=s.index,ok=bool(s.index and result["ok"]),automatic_resume=False,
               reason=result["reason"] if s.index else "operator_stop",until=s.obj["until"],
               stopped=True,ended=millis()//1000)
    owner.save(s.folder,"closed",final)
    return final
