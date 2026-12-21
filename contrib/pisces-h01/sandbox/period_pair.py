"""Second, non-renewing approval. No authorization inference from a stored API credential."""
from __future__ import annotations

from dataclasses import replace
import os
import runpy

from pisces_h01 import limits
from pisces_h01.codec import fields, hashed, millis, parse, require, uid
from pisces_h01.config import private
from pisces_h01.continuity.journal import integer
from pisces_h01.continuity.policy import FLASH_MAX, FLASH_MICRO, MIXED, Grant
from pisces_h01.continuity.providers.tariff import companion
from . import period_grant
from .native import BASE

VERSION="pisces.paired.foreground/1"
EXPORT="this-identity-explicit-workspace-manuscript-slack-and-derived-only"
ACTIVATE="one-remainder-with-existing-chatgpt-and-flash"
HANDOFF="pisces.paired.manual-continuation/1"
CONTINUE="one-manual-remainder-after-confirmed-local-withdrawal"
KEYS=("schema","id","guard","prefix","generation","previous","study","until","requests",
      "rounds","initiatives","flash_calls","peak_micro_cny","export","allow")


def fixed_count(calls,target):
    """A fixed-count handoff reserves *all* calls at peak price up front."""
    if not target:
        return min(calls,FLASH_MAX)
    quote=companion(1,"private",target=target)
    price=quote.price(quote.max_input,quote.max_output)
    return min(calls,FLASH_MAX,FLASH_MICRO//price)


def paired(g,*,live):
    require(g.paired_dm and g.policy_version=="compat.2" and not g.web_reads and
            live==(g.purpose=="private"),"pairing_required")
    target=g.profiles[0].target
    flash=companion(fixed_count(g.calls,target),g.purpose,live=live,target=target)
    return replace(g,profiles=g.profiles+(flash,),
                   policy_version=MIXED)


def passed(study,ident,now):
    require(study["schema"]=="pisces.synthetic.deepseek/1" and study["trial"]==uid(ident)
            and study["synthetic"] is True and study["external"] is True and study["status"]=="PASS"
            and 0<=now-study["end"]<86_400_000 and
            [x["mode"] for x in study["results"]]==["tools","text"],"real_study_required")
    for r in study["results"]:
        tool=r["mode"]=="tools"
        result=r["result"]
        require(r["simulated"] is False and r["status"]=="PASS" and r["model"]=="deepseek-flash"
                and result["first_used"] and result["pair_used"] and result["stopped"]
                and result["finish"]=="local_final" and not result["unknown"] and not result["withheld"]
                and result["units"]==len(r["wire"])>=3 and
                all(w["http"]==200 and w["status"]=="terminal" and w["usage"]
                    and w["request_effort"]=="max" for w in r["wire"]),"trial_incomplete")
        history=[w["history"] for w in r["wire"]]
        require((tool and result["tools"] and any(x["feedback"] and x["toolless"] for x in history)
                and all(x["opaque"]==x["assistants"] for x in history)) or
                (not tool and not result["tools"] and not any(x["opaque"] for x in history)),
                "trial_inheritance")


def residual(prior,summary,spent,groups,end,after,now,controls,*,installed=True,recovered=False):
    require(prior.purpose=="private" and prior.mode=="active" and prior.policy_version=="compat.2"
            and prior.primary=="codex" and prior.paired_dm and prior.profiles[0].model==period_grant.LIVE
            and prior.profiles[0].domains==period_grant.PRIVATE and prior.initiative_limit<=3
            and prior.until_ms==(end-limits.COMMIT_SECONDS)*1000 and prior.rest_ms in (0,300_000)
            and prior.calls<=controls.shared_requests and prior.rounds<=controls.shared_rounds
            and (not installed or (prior.receive<=controls.shared_max_output
                 and prior.inactivity_ms<=controls.shared_timeout*1000))
            and summary["grant"]==prior.id and not summary["failures"]
            and summary["phase"]==("recovered" if recovered else "drain")
            and not summary["inflight"] and not summary["tools"] and not summary["mailbox"]
            and summary["unanswered"]==int(recovered),"prior_authority")
    calls=prior.calls-integer(spent,0,prior.calls)
    rounds=prior.rounds-integer(summary["started"],0,prior.rounds)
    shares=prior.initiative_limit-integer(groups,0,prior.initiative_limit)
    require(calls>=1 and rounds>=1 and now<end<=now+controls.shared_seconds
            and end-max(after,now)>=limits.admission(prior.inactivity_ms//1000)+30,
            "insufficient_remainder")
    return dict(until=end,requests=calls,rounds=rounds,initiatives=shares,
                flash_calls=fixed_count(calls,prior.profiles[0].target),peak_micro_cny=FLASH_MICRO)


def bind(obj,adoption,prior,remaining,now,*,live):
    fields(obj,KEYS)
    require(obj["schema"]==VERSION and obj["allow"]==ACTIVATE and obj["export"]==EXPORT
            and obj["previous"]==prior.id==adoption["last_grant"]
            and obj["guard"]==adoption["guard_digest"] and obj["prefix"]==adoption["prefix"]["sha256"]
            and integer(obj["generation"],1)==adoption["generation"] and uid(obj["id"])!=prior.id
            and adoption["owner"]=="continuity" and adoption["personal"] and adoption["ready"]
            and adoption["remaining_snapshots"]>=1 and
            all(integer(obj[k])==v for k,v in remaining.items()),"residual_authority")
    uid(obj["study"])
    b=replace(prior.profiles[0],limit=remaining["requests"])
    return paired(replace(prior,id=obj["id"],duration_ms=prior.until_ms-now*1000,
                   calls=b.limit,profiles=(b,),rounds=remaining["rounds"],
                   web_reads=0,initiative_limit=remaining["initiatives"]),live=live)


def continuation(prior,info,frame,rows,adoption,obj,start,controls,*,installed=True,live=True):
    """New, manual consent for a single interrupted paired grant. Never a renewal."""
    carry=info["carry"]
    recovery=frame["recovery"]
    require(obj["schema"]==HANDOFF and obj["allow"]==CONTINUE and
            prior.policy_version==MIXED and not carry.get("manual") and
            carry["until"]==info["end"] and carry["study"]==obj["study"]
            and carry["requests"]==prior.calls and carry["rounds"]==prior.rounds
            and carry["initiatives"]==prior.initiative_limit and
            0<info["end"]-carry["origin"]<=controls.shared_seconds and
            carry["prior_requests"]+carry["prior_unsubmitted"]+prior.calls<=controls.shared_requests
            and carry["prior_rounds"]+prior.rounds<=controls.shared_rounds and
            carry["prior_initiatives"]+prior.initiative_limit<=3 and
            recovery.get("outer") and recovery["schema"]=="pisces.unsubmitted/1" and
            recovery["local_slots"]==1 and frame["mail"]["attempts"]==0 and
            rows and rows[-1]["withdrawn"] and rows[-1]["id"]==recovery["refused"]
            and sum(x["withdrawn"] for x in rows)==1,"manual_authority")
    # Re-evaluate the original constraints with the remaining wall time.
    base=replace(prior,profiles=(prior.profiles[0],),policy_version="compat.2")
    left=residual(base,frame["summary"],len(rows),0,info["end"],adoption["after"],
                  start,controls,installed=installed,recovered=True)
    flash=prior.backends["deepseek"]
    spent=[x for x in rows if x["provider"]=="deepseek"]
    n=min(left["requests"],flash.limit-len(spent))
    require(n>0 and all(x["charge"] is not None and 0<=x["charge"]<=x["held"] for x in spent)
            and flash.limit==carry["flash_calls"]<=FLASH_MAX and
            sum(x["held"] for x in spent)+n*flash.price(flash.max_input,flash.max_output)
               <=carry["peak_micro_cny"]==FLASH_MICRO,"manual_flash_budget")
    left["flash_calls"]=n
    fields(obj,KEYS)
    require(obj["previous"]==prior.id==adoption["last_grant"] and
            uid(obj["id"])!=prior.id and obj["guard"]==adoption["guard_digest"] and
            obj["prefix"]==adoption["prefix"]["sha256"] and obj["export"]==carry["export"]==EXPORT
            and integer(obj["generation"],1)==adoption["generation"] and
            adoption["owner"]=="continuity" and adoption["personal"] and adoption["ready"]
            and adoption["remaining_snapshots"]>=1 and
            all(integer(obj[k])==v for k,v in left.items()),"manual_scope")
    primary=replace(prior.profiles[0],limit=left["requests"])
    g=replace(prior,id=obj["id"],duration_ms=prior.until_ms-start*1000,calls=left["requests"],
              profiles=(primary,companion(n,prior.purpose,live=live,target=primary.target)),rounds=left["rounds"])
    return g,dict(previous=prior.id,manual=True,study=carry["study"],export=EXPORT,
                  origin=carry["origin"],prior_requests=carry["prior_requests"]+len(rows)-1,
                  prior_unsubmitted=carry["prior_unsubmitted"]+1,
                  prior_rounds=carry["prior_rounds"]+frame["summary"]["started"],
                  prior_initiatives=carry["prior_initiatives"],prior_flash=len(spent),
                  prior_hold=sum(x["held"] for x in spent),
                  prior_peak=sum(x["charge"] for x in spent),**left)


MONEY="pisces.paired.amount/1"
CASH_AUTH="one-drained-remainder-under-original-peak-cny"
DISPLAY="paired-device-filtered-deepseek-until-revocation"
ORIGINAL="paired-device-verbatim-deepseek-until-revocation"
PRICE_KEYS=tuple(k for k in KEYS if k!="flash_calls")+("paid_micro_cny","material","target","max_output")


def charge(rows):
    values=[x for x in rows if x["provider"]=="deepseek"]
    require(all(x["resolved"] and x["charge"] is not None and 0<=x["charge"]<=x["held"]
            and (x["withdrawn"] or x["sample"]["state"]=="completed") for x in values),
            "unsettled_flash")
    return len(values),sum(x["charge"] for x in values)


def price_history(path,info):
    """Recompute money from immutable receipts, not estimates copied by a client."""
    from . import managed_period as window,period_status
    prev=private(path.parent/("v2-"+uid(info["carry"]["previous"])),True)
    origin,frame=window.receipts(prev)
    parent=Grant.load(origin["authority"])
    stamp=window.read(prev/"sealed")
    require(parent.policy_version==MIXED and parent.purpose=="private" and
            parent.flash_paid_micro is None and not origin["carry"].get("manual") and
            all(info[k]==origin[k] for k in ("original_guard","instance","root","end")) and
            origin["previous"]+1==info["previous"]==stamp["generation"] and
            stamp["ok"] and stamp["stopped"] and stamp["replay_matches"] and
            stamp["digest"]==frame["digest"]==info["previous_digest"] and
            info["carry"]["study"]==origin["carry"]["study"] and
            origin["carry"]["origin"]==info["carry"]["origin"],"prior_window")
    return charge(list(period_status.usage_rows(prev,parent)))


def monetary(prior,info,frame,rows,groups,adoption,obj,start,controls,proof,*,installed=True,live=True):
    """One distinct manual change of policy. No extra time, slots, groups or currency."""
    carry=info["carry"]
    fields(obj,PRICE_KEYS)
    maximum=integer(obj["max_output"],1,limits.SHARED_OUTPUT)
    require(not installed or maximum<=controls.shared_max_output,"installed_policy")
    recovery=frame.get("recovery")
    if recovery:
        require(recovery.get("limit") and not recovery.get("outer") and
                recovery["schema"]=="pisces.unsubmitted/1" and recovery["local_slots"]==1 and
                rows and rows[-1]["id"]==recovery["limit"] and
                rows[-1]["provider"]=="codex" and rows[-1]["resolved"] and
                rows[-1]["sample"]["state"]=="rejected" and rows[-1]["sample"]["out_tok"]>prior.receive,
                "limit_recovery")
    require(obj["schema"]==MONEY and obj["allow"]==CASH_AUTH and
            prior.policy_version==MIXED and prior.flash_paid_micro is None and
            carry.get("manual") is True and not carry.get("monetary") and
            obj["study"]==carry["study"] and carry["until"]==info["end"] and
            0<info["end"]-carry["origin"]<=controls.shared_seconds and
            carry["requests"]==prior.calls and carry["rounds"]==prior.rounds and
            carry["initiatives"]==prior.initiative_limit and
            carry["prior_requests"]+carry["prior_unsubmitted"]+prior.calls<=controls.shared_requests and
            carry["prior_rounds"]+prior.rounds<=controls.shared_rounds and
            carry["prior_initiatives"]+prior.initiative_limit<=3 and
            (carry["prior_flash"],carry["prior_peak"])==proof and
            frame["summary"]["started"]==frame["summary"]["ended"]
            and not frame["mail"]["unknown"] and not frame["mail"]["fault"],"amount_authority")
    base=replace(prior,profiles=(prior.profiles[0],),policy_version="compat.2")
    left=residual(base,frame["summary"],len(rows)+int(bool(recovery)),groups,
                  info["end"],adoption["after"],start,controls,installed=installed,
                  recovered=bool(recovery))
    left.pop("flash_calls")
    ds,peak=charge(rows)
    paid=integer(proof[1],0,FLASH_MICRO)+peak
    require(integer(obj["paid_micro_cny"],0,FLASH_MICRO)==paid and
            all(integer(obj[k])==v for k,v in left.items()) and
            obj["previous"]==prior.id==adoption["last_grant"] and
            uid(obj["id"])!=prior.id and obj["guard"]==adoption["guard_digest"] and
            obj["prefix"]==adoption["prefix"]["sha256"] and obj["export"]==carry["export"]==EXPORT and
            integer(obj["generation"],1)==adoption["generation"] and
            adoption["owner"]=="continuity" and adoption["personal"] and adoption["ready"] and
            adoption["remaining_snapshots"]>=1 and
            ((obj["material"]=="off" and obj["target"] is None) or
             (obj["material"]==DISPLAY and type(obj["target"]) is str and len(obj["target"])==64)),
            "amount_scope")
    primary=replace(prior.profiles[0],limit=left["requests"],
                    max_output=max(prior.ordinary_receive,maximum))
    flash=companion(left["requests"],prior.purpose,live=live,money=True,target=primary.target)
    g=replace(prior,id=obj["id"],duration_ms=prior.until_ms-start*1000,calls=left["requests"],
              profiles=(primary,flash),rounds=left["rounds"],initiative_limit=left["initiatives"],
              flash_paid_micro=paid,receive=maximum)
    cancelled=sum(x["withdrawn"] for x in rows)
    return g,dict(previous=prior.id,monetary=True,study=carry["study"],export=EXPORT,
                  origin=carry["origin"],prior_requests=carry["prior_requests"]+len(rows)-cancelled,
                  prior_unsubmitted=carry["prior_unsubmitted"]+cancelled+int(bool(recovery)),
                  prior_rounds=carry["prior_rounds"]+frame["summary"]["started"],
                  prior_initiatives=carry["prior_initiatives"]+groups,prior_flash=proof[0]+ds,
                  prior_peak=paid,material=obj["material"],target=obj["target"],**left)


def authorize(p,adoption,raw):
    from . import deep_trial,managed_period as window,period_service,period_status
    require(not os.geteuid() and p.real and hashed(p.info)==adoption["guard_digest"]
            and p.info["profile"]==period_grant.LIVE,"operator_only")
    obj=parse(raw,2048)
    amount=type(obj) is dict and obj.get("schema")==MONEY
    fields(obj,PRICE_KEYS if amount else KEYS)
    if amount and obj["material"]==DISPLAY:
        from .period_observer import audience
        require(obj["target"]==audience(),"device_changed")
    ident=uid(obj["study"])
    proof=private(private(deep_trial.ROOT,True)/ident,True)
    passed(window.read(proof/"report"),ident,millis())
    require(runpy.run_path(str(BASE/"admin/deepseek-key"))["status"](),"credential_absent")
    path=private(p.base/("v2-"+uid(adoption["last_grant"])),True)
    info,frame=window.receipts(path)
    prior=Grant.load(info["authority"])
    seal=window.read(path/"sealed")
    recovery=frame.get("recovery")
    if recovery:
        require(seal.get("recovered") and recovery["schema"]=="pisces.unsubmitted/1"
                and recovery["local_slots"]==1 and (frame["mail"]["attempts"]==0 or
                     amount and recovery.get("limit") and seal.get("output_limit")) and
                seal["unsubmitted"]==1 and frame["report"]["refused_local"]==1,
                "handoff_recovery_proof")
    require(not period_service.held(path/"grant") and (recovery or (path/"drain").is_file())
            and not os.path.lexists(path/"halt") and not os.path.lexists(path/"returned")
            and seal["ok"] and seal["stopped"] and seal["replay_matches"] and not seal["automatic_resume"]
            and info["instance"]==p.info["instance"] and info["original_guard"]==hashed(p.info)
            and info["root"]==seal["root"]==adoption["root"] and
            info["previous"]+1==seal["generation"]==p.seq and
            frame["digest"]==seal["digest"]==adoption["continuity_digest"] and
            seal["compatibility"]["prefix"]==adoption["prefix"] and
            not any(seal["pending"].values()) and not frame["report"]["pending"] and
            not frame["mail"]["unknown"] and not frame["mail"]["fault"],"handoff_not_closed")
    rows=list(period_status.usage_rows(path,prior))
    manual=prior.policy_version==MIXED
    require(len(rows)==frame["report"]["used"]+int(bool(manual and recovery and recovery.get("outer"))) and all(r["resolved"] and
            (r["withdrawn"] and manual or all(r["sample"][k] is not None for k in ("in_tok","out_tok"))) for r in rows),
            "prior_meter")
    attempts=[window.read(x) for x in path.glob("mail-attempt-*")]
    groups={uid(x["request"]) for x in attempts if x["purpose"]=="share"}
    withheld=1 if recovery else 0
    if amount:
        g,p.carry=monetary(prior,info,frame,rows,len(groups),adoption,obj,p.started,p.controls,
                              price_history(path,info),installed=os.path.lexists(limits.PATH))
    elif manual:
        require(recovery and not attempts,"manual_proof")
        g,p.carry=continuation(prior,info,frame,rows,adoption,obj,p.started,p.controls,
                              installed=os.path.lexists(limits.PATH))
    else:
        left=residual(prior,frame["summary"],len(rows)+withheld,len(groups),info["end"],
                      adoption["after"],p.started,p.controls,installed=os.path.lexists(limits.PATH),
                      recovered=bool(recovery))
        g=bind(obj,adoption,prior,left,p.started,live=True)
        p.carry=dict(previous=prior.id,prior_requests=len(rows),prior_rounds=frame["summary"]["started"],
                     prior_initiatives=len(groups),prior_unsubmitted=withheld,origin=info["start"],
                     study=ident,export=EXPORT,**left)
    require(not os.path.lexists(p.base/("v2-"+g.id)),"period_used")
    p.limit,p.requests,p.until=g.rounds,g.calls,info["end"]
    p.deadline=min(p.deadline,p.elapsed()+p.until-p.clock())
    if recovery:
        p.carry["unanswered"]=uid(recovery["incoming"])
        adoption["unanswered"]=p.carry["unanswered"]
    return g


def describe(g):
    require(g.policy_version==MIXED,"mixed_scope")
    b=g.backends["deepseek"]
    return dict(period_grant.describe(g),mode="preflight-paired",provider="codex+deepseek",
                owl=g.managed_image,background_slots=g.scheduling.background,
                flash_calls=b.limit if g.flash_paid_micro is None else None,
                paid_micro_cny=g.flash_paid_micro,peak_micro_cny=b.cost_cap,flash_mode=b.mode,
                flash_model=b.model,flash=g.choices("deepseek","monolith"),
                peak_per_request=b.price(b.max_input,b.max_output),export=EXPORT)
