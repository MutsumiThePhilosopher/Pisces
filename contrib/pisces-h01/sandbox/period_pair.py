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
KEYS=("schema","id","guard","prefix","generation","previous","study","until","requests",
      "rounds","initiatives","flash_calls","peak_micro_cny","export","allow")


def paired(g,*,live):
    require(g.paired_dm and g.policy_version=="compat.2" and not g.web_reads and
            live==(g.purpose=="private"),"pairing_required")
    return replace(g,profiles=g.profiles+(companion(g.calls,g.purpose,live=live),),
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
            and prior.until_ms==(end-limits.COMMIT_SECONDS)*1000 and prior.rest_ms==300_000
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
                flash_calls=min(calls,FLASH_MAX),peak_micro_cny=FLASH_MICRO)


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


def authorize(p,adoption,raw):
    from . import deep_trial,managed_period as window,period_service,period_status
    require(not os.geteuid() and p.real and hashed(p.info)==adoption["guard_digest"]
            and p.info["profile"]==period_grant.LIVE,"operator_only")
    obj=fields(parse(raw,2048),KEYS)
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
                and recovery["local_slots"]==1 and frame["mail"]["attempts"]==0 and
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
    require(len(rows)==frame["report"]["used"] and all(r["resolved"] and
            all(r["sample"][k] is not None for k in ("in_tok","out_tok")) for r in rows),
            "prior_meter")
    attempts=[window.read(x) for x in path.glob("mail-attempt-*")]
    groups={uid(x["request"]) for x in attempts if x["purpose"]=="share"}
    withheld=1 if recovery else 0
    left=residual(prior,frame["summary"],len(rows)+withheld,len(groups),info["end"],
                  adoption["after"],p.started,p.controls,installed=os.path.lexists(limits.PATH),
                  recovered=bool(recovery))
    g=bind(obj,adoption,prior,left,p.started,live=True)
    require(not os.path.lexists(p.base/("v2-"+g.id)),"period_used")
    p.limit,p.requests,p.until=g.rounds,g.calls,info["end"]
    p.deadline=min(p.deadline,p.elapsed()+p.until-p.clock())
    p.carry=dict(previous=prior.id,prior_requests=len(rows),prior_rounds=frame["summary"]["started"],
                 prior_initiatives=len(groups),prior_unsubmitted=withheld,origin=info["start"],
                 study=ident,export=EXPORT,**left)
    if recovery:
        p.carry["unanswered"]=uid(recovery["incoming"])
        adoption["unanswered"]=p.carry["unanswered"]
    return g


def describe(g):
    require(g.policy_version==MIXED,"mixed_scope")
    b=g.backends["deepseek"]
    return dict(period_grant.describe(g),mode="preflight-paired",provider="codex+deepseek",
                flash_calls=b.limit,peak_micro_cny=b.cost_cap,flash_mode=b.mode,
                flash_model=b.model,flash=g.choices("deepseek","monolith"),
                peak_per_request=b.price(b.max_input,b.max_output),export=EXPORT)
