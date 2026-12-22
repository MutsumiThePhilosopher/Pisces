"""Explicit operator funding after a closed, expired foreground authorization.

The old grant never reopens. All receipts, including incidents in the original
ledger, remain mandatory. Only the signed boundary changes which charges count
against this new authority. No timers, discovery of new credit or auto-restart.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
import os

from pisces_h01.codec import fields,hashed,require,uid
from pisces_h01.config import private
from pisces_h01.continuity.journal import integer,digest
from pisces_h01.continuity.policy import EXTENDED_MICRO,FLASH_LONG,TERRA_TOTAL,MIXED,OWL,PAIRED_OUTPUT,FLASH_STREAMS,UNLIMITED
from . import managed_period as owner,period_pair,period_window,period_span as span,period_crossed,period_terminal,period_late
from . import period_refresh as refresh
from . import period_timeout as timeout
from . import period_delivery as delivery
from . import period_revision as revision
from . import period_sharing as sharing
from . import period_resume as resume
from . import period_read_resume as public_read
from . import period_cadence as cadence

UNIFIED="pisces.unified-agency/1"
EVENTS="pisces.inbox-events/1"
JOINED=resume.review.JOIN_MODE
NEW="pisces.paired.until/8"
CONTINUE="pisces.paired.until/9"
RESIZE="pisces.paired.until/10"
RAISE_OUTPUT="one-drained-successor-50000-same-funds"
SCHEMAS=(NEW,CONTINUE,RESIZE,refresh.SCHEMA,timeout.SCHEMA,delivery.SCHEMA,revision.SCHEMA,sharing.SCHEMA,resume.SCHEMA,cadence.SCHEMA,public_read.SCHEMA)
ALLOW="one-new-budget-after-closed-expiry"
FOLLOW="one-drained-successor-no-new-budget"
KEYS=span.KEYS+span.EXTRA+("context","funding","pair")
FIXED=("guard","export","material","target","max_output","flash_output","wide","terra_limit","peak_micro_cny")
FUNDS=("anchor","id","issued","receipt")


def check_agency(terms,carry,grant):
    """The signed terms, carried authority and actual scheduler must agree."""
    if period_pair.ORIGINAL in (terms.get("material"),carry.get("material")):
        require(grant.managed_image and terms.get("schema") in SCHEMAS
                and terms.get("owl")==carry.get("owl")==OWL
                and terms.get("material")==carry.get("material")==period_pair.ORIGINAL
                and digest(terms.get("target"))==carry.get("target"),"display_authority")
    if grant.initiative_limit==UNLIMITED or terms.get("initiatives")==UNLIMITED:
        require(grant.managed_image and terms.get("schema") in SCHEMAS
                and terms.get("owl")==carry.get("owl")==OWL
                and grant.initiative_limit==terms.get("initiatives")==UNLIMITED,
                "initiative_authority")
    if grant.scheduling.unified_agency or grant.event_dm:
        expected = JOINED if grant.research_inbox else EVENTS if grant.event_dm else UNIFIED
        require(grant.managed_image and terms.get("schema") in SCHEMAS
                and (expected!=JOINED or resume.explicit(terms)
                     and resume.review.for_terms(terms) is resume.review.JOIN)
                and terms.get("owl")==carry.get("owl")==OWL
                and terms.get("agency")==carry.get("agency")==expected,"agency_authority")
    else:
        require("agency" not in terms and "agency" not in carry,"agency_authority")


def clock_policy(obj):
    """Only a reviewed operator scope can retain its existing long window."""
    if obj["schema"]==cadence.SCHEMA:
        return cadence
    return sharing if obj["schema"]==sharing.SCHEMA else period_terminal.finite(obj)


def unbounded_sharing(obj):
    # Fresh OWL terms may carry the explicit setting. Legacy incident
    # handoffs still have their own narrower, receipt-bound authorities.
    return ((obj.get("schema") in (NEW,CONTINUE,RESIZE) and obj.get("owl")==OWL
             and obj.get("initiatives")==UNLIMITED) or sharing.explicit(obj)
            or resume.explicit(obj) or cadence.explicit(obj) or public_read.explicit(obj))


def metered(obj,balance):
    expected=balance.terms(unlimited=unbounded_sharing(obj))
    return all(type(obj[k]) is type(v) and obj[k]==v for k,v in expected.items())


def same_scope(obj,parent):
    """Keep the original display and sharing scope across a reviewed mode change."""
    if "agency" in obj and (obj["agency"] not in (UNIFIED, EVENTS, JOINED) or obj.get("owl")!=OWL):
        return False
    transition=(resume.review.for_terms(obj) is resume.review.JOIN and resume.explicit(obj)
                and hashed(parent)==resume.review.JOIN.parent)
    if obj.get("agency")==JOINED and not transition:
        return False
    if obj["schema"]!=NEW and not transition and obj.get("agency")!=parent.get("agency"):
        return False
    unlimited=obj["initiatives"]==UNLIMITED
    if unlimited and obj.get("owl")!=OWL:
        return False
    if (obj["schema"]!=NEW and not sharing.explicit(obj)
            and unlimited!=(parent.get("initiatives")==UNLIMITED)):
        return False
    if obj["material"] not in (period_pair.DISPLAY,period_pair.ORIGINAL):
        return False
    if obj["material"]==period_pair.ORIGINAL and obj.get("owl")!=OWL:
        return False
    if "reading" in obj:
        # The operator may attach an explicit set at authorization. Never
        # infer consent from installed files. A simple resume cannot swap sets.
        digest(obj["reading"])
        if (obj.get("owl")!=OWL or
                obj["schema"]==CONTINUE and obj["reading"]!=parent.get("reading")):
            return False
    if obj["schema"]==revision.SCHEMA:
        return revision.same_scope(obj,parent)
    if obj["schema"]==NEW:
        return all(obj[k]==parent[k] for k in FIXED if k!="material")
    if obj["schema"]!=RESIZE:
        return all(obj[k]==parent[k] for k in FIXED)
    return (obj["allow"] in (RAISE_OUTPUT,period_terminal.RESIZE) and parent["schema"] in (NEW,CONTINUE)
            and obj.get("owl")==parent.get("owl")==OWL
            and obj["max_output"]==obj["flash_output"]==PAIRED_OUTPUT
            and parent["max_output"]==parent["flash_output"]==FLASH_LONG
            and all(obj[k]==parent[k] for k in FIXED if k not in ("max_output","flash_output")))


def receipt(previous,carry,stamp,closed,total):
    """Commit the old spend and identity to this exact handoff, not to a clock alone."""
    return hashed(dict(grant=uid(previous),authority=digest(carry["authority"]),
                       generation=stamp["generation"],state=stamp["digest"],epoch=stamp["epoch"],
                       closed=closed,totals=asdict(total)))


def before(total,after):
    return span.Meter(**{k:integer(v-getattr(after,k)) for k,v in asdict(total).items()})


def closed(base,report,now):
    """Verify one new-style closed span, including the snapshot at the far end."""
    path=private(base/("v2-"+uid(report["last_grant"])),True)
    info,frame=owner.receipts(path)
    carry=info["carry"]
    folder=private(base/("span-"+uid(carry["span"])),True)
    record=owner.read(folder/"authority")
    obj=fields(record["terms"],KEYS,("owl","reviewed","reading","refresh","agency"))
    require(refresh.fee(obj)==carry.get("study_debit",0),"study_carry")
    from pisces_h01.continuity.policy import Grant
    bound=Grant.load(info["authority"])
    check_agency(obj,carry,bound)
    require(bound.backends["deepseek"].target==span.requested_window(obj)
            and bound.backends["codex"].target==span.terra_target(obj)
            and bound.backends["codex"].verified_window_tokens==span.terra_bound(obj)
            and bound.receive==bound.backends["codex"].max_output==obj["max_output"]
            and bound.backends["deepseek"].max_output==obj["flash_output"]
            and bound.managed_image==("owl" in obj),"epoch_window")
    end=owner.read(folder/"closed")
    stamp=owner.read(path/"sealed")
    policy=clock_policy(obj)
    if policy in (cadence, public_read) or resume.public_hold(obj):
        require(bound.rest_ms==0 and bound.initiative_limit==UNLIMITED,"round_cadence")
        cadence.match(obj,bound)
    if policy:
        require(carry["inbox_start"]==period_terminal.inbox_boundary(
            policy,obj,record["started"],info["start"]),"timeout_mail")
    summary=frame["summary"]
    reason=stamp["reason"]
    terminal=report.get("terminal_review")
    require(not (terminal and report.get("crossed_review")),"ambiguous_review")
    interrupted=(reason==period_late.PHASE and not terminal and not report.get("crossed_review")
                 and period_late.verify(path,info,frame,stamp))
    reviewed=interrupted or not stamp["ok"] and (period_terminal.verify(path,info,frame,stamp,terminal)
                if terminal else period_crossed.verify(path,info,frame,stamp,report.get("crossed_review")))
    require(reviewed or reason=="drain" and all(private(p/"drain").stat().st_size==0 for p in (folder,path))
            or reason in ("budget","rounds","time_margin") and
            not any(os.path.lexists(p/"drain") for p in (folder,path)),"unplanned_end")
    require((reviewed or stamp["ok"] and end["ok"]) and stamp["stopped"] and end["stopped"]
            and reason==end["reason"] and not end["automatic_resume"] and
            obj["schema"] in SCHEMAS and carry["span"]==obj["id"]
            and record["stamp"]==carry["authority"]==hashed(obj)
            and obj.get("owl")==carry.get("owl") and obj.get("reading")==carry.get("reading")
            and record["started"]<=info["start"]<=end["ended"]<=now
            and end["blocks"]==carry["block"] and end["until"]==carry["until"]==obj["until"]
            and valid_clock(obj,record["started"])
            and report["guard_digest"]==obj["guard"]==info["original_guard"]
            and report["generation"]==stamp["generation"]==obj["generation"]+carry["block"]
            and stamp["epoch"]==report["epoch"] and stamp["digest"]==report["continuity_digest"]
            and stamp["mail"]==frame["mail"] and (interrupted or not stamp.get("recovered") and "recovery" not in frame)
            and summary["grant"]==report["last_grant"] and summary["started"]==summary["ended"]
            and (reviewed or not summary["failures"])
            and summary["unanswered"]==int(bool(terminal and terminal["schema"]==revision.PROOF))
            and not any(summary[k] for k in ("mailbox","tools","queued","inflight","computing"))
            and (interrupted or not os.path.lexists(path/"stage"))
            and not any(os.path.lexists(path/k) for k in ("owner-revoked","returned","halt"))
            and not os.path.lexists(folder/"halt"),"epoch_not_closed")
    return obj,carry,reason


def history(base,report,now):
    """Walk span boundaries to the original reviewed inbox incident.

    account() independently checks the full chain of individual grant seals.
    Neither path trusts a caller-supplied offset or an unverified predecessor.
    """
    cursor=report
    chain=[]
    while True:
        tip=private(base/("v2-"+uid(cursor["last_grant"])),True)
        info=owner.read(tip/"grant")
        folder=private(base/("span-"+uid(info["carry"]["span"])),True)
        terms=owner.read(folder/"authority")["terms"]
        if terms["schema"] not in SCHEMAS:
            legacy,review,_=period_window.archived(base,cursor,now)
            return legacy,review,chain
        terms,carry,reason=closed(base,cursor,now)
        chain.append((terms,carry,reason))
        prev=private(base/("v2-"+uid(terms["previous"])),True)
        prior=owner.read(prev/"sealed")
        require(terms["generation"]==prior["generation"]<cursor["generation"]
                and terms["prefix"]==prior["compatibility"]["prefix"]["sha256"],"epoch_ancestry")
        auth=owner.read(folder/"authority")
        review=auth.get("crossing")
        terminal=auth.get("terminal")
        require(not (review and terminal),"ambiguous_review")
        require(("reviewed" not in terms and review is None and terminal is None) or
                (terminal and period_terminal.matches(terms,terminal) and terms["reviewed"]==hashed(terminal)) or
                (review and terms["reviewed"]==hashed(review) and terms["schema"]==CONTINUE
                 and terms["allow"]==period_crossed.ALLOW),"review_history")
        # The historical window must prove its own clean drain. The current
        # tip's pending unit belongs only to the tip, which stays ineligible
        # for every ordinary launch.
        historical_ready=(prior["ok"] and prior["stopped"] and prior["replay_matches"]
                          and not prior["automatic_resume"] and not any(prior["pending"].values())
                          and not report.get("pending_periods") and not report.get("old_incomplete"))
        cursor=dict(report,generation=terms["generation"],last_grant=terms["previous"],
                    epoch=prior["epoch"],continuity_digest=prior["digest"],ready=historical_ready,
                    pending=prior["pending"],crossed_review=review,terminal_review=terminal)


@dataclass(frozen=True)
class Book:
    prior: dict
    end: str
    total: span.Meter
    checkpoints: dict
    receipt: str
    inbox: int | None
    review: dict
    window: dict
    isolated_tokens: int = 0

    def spent(self,terms):
        grant=uid(terms["funding"]["anchor"])
        require(grant in self.checkpoints,"funding_anchor")
        return self.checkpoints[grant]


def reconcile(base,guard,report,now):
    legacy,review,chain=history(base,report,now)
    points={}
    total,template=span.account(base,guard,report,review=review,window=legacy["window"],checkpoints=points)
    parent=legacy
    end="drain"
    inbox=None
    for terms,carry,reason in reversed(chain):
        require(terms["predecessor_span"]==parent["id"] and same_scope(terms,parent)
                and terms["previous"] in points,"epoch_parent")
        if terms["schema"]==NEW:
            old=before(total,points[terms["previous"]])
            evidence=boundary(base,terms["previous"],old,parent)
            require(terms["allow"]==ALLOW and terms["funding"]["id"]==terms["id"]
                    and terms["funding"]["anchor"]==terms["previous"]
                    and terms["funding"]["receipt"]==evidence
                    and parent["until"]<=terms["funding"]["issued"]<=carry["inbox_start"]<terms["until"],
                    "epoch_history")
            inbox=carry["inbox_start"]
        else:
            started=None
            policy=clock_policy(terms)
            if refresh.required(terms) or policy:
                started=owner.read(private(base/("span-"+uid(terms["id"])),True)/"authority")["started"]
            if refresh.required(terms):
                old=before(total,points[terms["previous"]])
                refresh.verify(terms,started,boundary(base,terms["previous"],old,parent))
            require(continuation(terms,end) and parent["schema"] in SCHEMAS
                    and terms.get("owl")==parent.get("owl")
                    and refresh.inherited(terms,parent,started)
                    and ((getattr(policy,"INBOX",started)<=carry["inbox_start"]<terms["until"]) if policy
                         else carry["inbox_start"]==inbox),"epoch_continuation")
        require(carry["origin"]==inbox,"epoch_origin")
        delta=before(points[terms["funding"]["anchor"]],points[terms["previous"]])
        delta=refresh.charged(delta,terms)
        require(metered(terms,delta),"epoch_meter")
        parent,end=terms,reason
    proof=boundary(base,report["last_grant"],total,parent)
    isolated=sum(span.TERRA_HOLD for terms,_,_ in chain if resume.explicit(terms))
    return Book(parent,end,total,points,proof,inbox,review,legacy["window"],isolated),template


def boundary(base,grant,total,parent):
    path=private(base/("v2-"+uid(grant)),True)
    carry=owner.read(path/"grant")["carry"]
    folder=private(base/("span-"+uid(carry["span"])),True)
    require(carry["authority"]==hashed(parent) and carry["span"]==parent["id"],"epoch_boundary")
    return receipt(grant,carry,owner.read(path/"sealed"),owner.read(folder/"closed"),total)


def continuation(obj,end):
    if obj["schema"]==public_read.SCHEMA:
        return end==public_read.PHASE and public_read.explicit(obj)
    if obj["schema"]==cadence.SCHEMA:
        required=period_late.PHASE if obj.get("allow")==cadence.tail.ALLOW else "drain"
        return end==required and cadence.explicit(obj)
    if obj["schema"]==resume.SCHEMA:
        return end==resume.PHASE and resume.explicit(obj)
    if obj["schema"]==sharing.SCHEMA:
        return end=="drain" and sharing.explicit(obj)
    if period_terminal.finite(obj):
        return end=="segment_failed" and period_terminal.allowed(obj)
    if obj["schema"]==refresh.SCHEMA:
        return (end==period_late.PHASE and obj["allow"]==refresh.ALLOW
                and "refresh" in obj and "reviewed" not in obj)
    if end==period_late.PHASE:
        return obj["schema"]==CONTINUE and obj["allow"]==period_late.FOLLOW and "reviewed" not in obj
    if end=="segment_failed" and period_terminal.allowed(obj):
        return True
    if obj["schema"]==RESIZE:
        return end=="drain" and obj["allow"]==RAISE_OUTPUT and "reviewed" not in obj
    if end=="drain":
        return obj["allow"]==FOLLOW and "reviewed" not in obj
    return end=="segment_failed" and obj["allow"]==period_crossed.ALLOW and "reviewed" in obj


def valid_clock(obj,started):
    policy=clock_policy(obj)
    if policy:
        return policy.window(obj,started)
    return 0<obj["until"]-started<=span.MAXIMUM


def bind(obj,report,template,book,now,target,pair):
    """This entry accepts only a new, separately supplied root operator document."""
    fields(obj,KEYS,("owl","reviewed","reading","refresh","agency"))
    refresh.fee(obj)
    require("owl" not in obj or obj["owl"]==OWL,"owl_authority")
    terms=book.prior
    prior,info=template
    carry=info["carry"]
    funding=fields(obj["funding"],FUNDS)
    issued=integer(funding["issued"],1,now)
    policy=clock_policy(obj)
    if resume.public_hold(obj) or policy is public_read:
        cadence.match(terms,prior)
        require(prior.managed_image and prior.rest_ms == 0 and prior.web_reads == UNLIMITED
                and prior.initiative_limit == UNLIMITED
                and carry.get("isolated_tokens") == book.isolated_tokens >= span.TERRA_HOLD,
                "public_handoff")
    if policy in (sharing,cadence):
        require(continuation(obj,book.end) and prior.managed_image and prior.paired_dm,
                "initiative_handoff")
    if policy is cadence:
        gap=0 if obj.get("allow") in (cadence.tail.ALLOW,cadence.READ) else 300000
        require(prior.rest_ms==gap and prior.initiative_limit==UNLIMITED
                and book.isolated_tokens>=span.TERRA_HOLD
                and carry.get("isolated_tokens")==book.isolated_tokens,"round_cadence")
    approval=resume.review.for_terms(obj)
    ceiling=approval.until if approval else policy.UNTIL if policy else issued+span.MAXIMUM
    until=integer(obj["until"],now+span.MINIMUM,ceiling)
    requested=span.requested_window(obj)
    prior_limit=getattr(prior.backends["codex"],"verified_window_tokens",None)
    require(prior_limit is None or span.terra_bound(obj) is not None,"missing_terra_window")
    terminal=report.get("terminal_review")
    if book.end in ("segment_failed",resume.PHASE,public_read.PHASE):
        require((book.end==public_read.PHASE)==(policy is public_read),"read_reason")
        require((book.end==resume.PHASE)==(policy is resume),"hold_reason")
        proof=terminal or report.get("crossed_review")
        require(proof and (period_terminal.matches(obj,terminal) and not report.get("crossed_review")
                if terminal else obj["schema"]==CONTINUE and obj["allow"]==period_crossed.ALLOW)
                and obj.get("reviewed")==hashed(proof)
                and proof["grant"]==prior.id and proof["state"]==report["continuity_digest"]
                and proof["epoch"]==report["epoch"],"review_scope")
        if policy:
            require(policy.parent_matches(obj["generation"],proof["state"],prior.id,hashed(terms),
                                           proof["receipt"]),"timeout_parent")
    else:
        require("reviewed" not in obj and not terminal and not report.get("crossed_review"),"unexpected_review")
    if obj["schema"]==NEW:
        require(obj["allow"]==ALLOW and issued>=terms["until"] and
                uid(funding["anchor"])==prior.id and funding["id"]==obj["id"]
                and digest(funding["receipt"])==book.receipt,"new_funding")
        balance=span.Meter()
        inbox=now
    else:
        require(obj["schema"] in SCHEMAS and continuation(obj,book.end)
                and terms["schema"] in SCHEMAS and obj.get("owl")==terms.get("owl") and
                refresh.inherited(obj,terms,now)
                and obj["id"]!=funding["id"] and issued<=book.inbox<until,"no_extension")
        if refresh.required(obj):
            refresh.verify(obj,now,book.receipt)
        balance=refresh.charged(book.spent(obj),obj)
        inbox=book.inbox
    require(same_scope(obj,terms) and uid(obj["study"])
            and requested is not None and digest(obj["pair"])==pair
            and ("owl" not in obj or requested==524288)
            and uid(obj["id"]) not in (prior.id,uid(obj["predecessor_span"]))
            and obj["predecessor_span"]==carry["span"]==terms["id"]
            and carry["authority"]==hashed(terms) and carry["until"]==terms["until"]
            and obj["previous"]==prior.id==report["last_grant"]
            and obj["guard"]==report["guard_digest"] and obj["prefix"]==report["prefix"]["sha256"]
            and integer(obj["generation"],1)==report["generation"]
            and (resume.eligible(report,obj) if policy in (resume,public_read) else report["ready"])
            and report["personal"] and report["owner"]=="continuity" and report["remaining_snapshots"]>0
            and not report.get("queue_review") and not report.get("fault_review")
            and obj["wide"] is report["wide_archive"] is True
            and prior.policy_version==MIXED and prior.mode=="active" and prior.purpose=="private"
            and prior.paired_dm and prior.terra_spent is not None and prior.flash_paid_micro is not None
            and (prior.rest_ms==300000 or prior.rest_ms==0 and
                 (policy in (resume,public_read) and (cadence.explicit(terms) or resume.explicit(terms))
                  or resume.review.for_terms(obj) is resume.review.NOTES and public_read.explicit(terms)
                  or policy is cadence and obj["allow"] in (cadence.tail.ALLOW,cadence.READ)
                  and cadence.explicit(terms)))
            and bool(prior.web_reads)==(resume.public_hold(obj) or policy is public_read) and prior.max_outstanding==1
            and prior.inactivity_ms==300000 and prior.ordinary_inactivity_ms==63000
            and prior.effort=="max" and prior.ordinary_effort=="high" and prior.ordinary_receive==2048
            and prior.receive==prior.backends["codex"].max_output==terms["max_output"]
            and prior.backends["deepseek"].max_output==terms["flash_output"]
            and obj["max_output"]==obj["flash_output"] and obj["max_output"] in FLASH_STREAMS
            and obj["export"]==carry["export"]==period_pair.EXPORT
            and carry["material"]==terms["material"] and obj["material"] in (period_pair.DISPLAY,period_pair.ORIGINAL)
            and obj["target"]==carry["target"]==target and integer(obj["terra_limit"])==TERRA_TOTAL
            and integer(obj["peak_micro_cny"])==EXTENDED_MICRO and balance.room(obj["flash_output"],target=requested)
            and metered(obj,balance),"funding_scope")
    return hashed(obj),balance,inbox


def pairing(instance):
    from . import slack_pair,period_echo
    with slack_pair.Store().locked() as store:
        return digest(period_echo.verified_pair(store,instance,store.verify()["binding"]))
