"""One-use operator authority. No account, key, arbitrary model, path or URL on input."""
from __future__ import annotations

import os

from pisces_h01 import limits, meter
from pisces_h01.codec import fields, hashed, parse, require, uid
from pisces_h01.continuity.journal import integer
from pisces_h01.continuity.policy import Backend, Grant, selected, window
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.providers.compat import LIVE
from . import web_gate

LIVE_VERSION="pisces.terra.foreground/2"
WINDOW_VERSION="pisces.terra.foreground/3"
PRIVATE=("private","workspace","slack","public")
KEYS=("schema","id","guard","prefix","generation","until","requests","rounds",
      "model","max_output","idle","reply_parts","followups","initiative_limit",
      "coalesce_ms","public_reads","concurrency","retention","paired_only","allow")


def validate(data, report, pin, controls, now, *, policy_installed, reads):
    """The operator supplies exact expected hashes from the last stopped preflight."""
    obj=fields(data,KEYS,("context",))
    default=dict(schema=meter.VERSION) if obj["schema"]==WINDOW_VERSION else None
    target=selected(obj.get("context",default))
    require("context" not in obj or target,"context_profile")
    require(obj["schema"] in (LIVE_VERSION,WINDOW_VERSION) and obj["model"]==pin==LIVE and
            obj["guard"]==report["guard_digest"] and obj["prefix"]==report["prefix"]["sha256"]
            and report["personal"] and report["ready"] and report["remaining_snapshots"]>=1
            and integer(obj["generation"],1)==report["generation"],"wrong_handoff")
    require(obj["retention"]=="existing-private-slot" and obj["paired_only"] is True
            and obj["allow"]=="one-period-with-existing-chatgpt" and
            integer(obj["concurrency"],1,1)==1,"activation_required")
    end=integer(obj["until"],now+200,now+controls.shared_seconds)
    output=integer(obj["max_output"],1,limits.SHARED_OUTPUT)
    idle=integer(obj["idle"],1,limits.SHARED_SECONDS)
    if policy_installed:
        require(output<=controls.shared_max_output and idle<=controls.shared_timeout,
                "installed_policy")
    require(end-now>=limits.admission(idle)+30,"window_margin")
    calls=integer(obj["requests"],1,controls.shared_requests)
    rounds=integer(obj["rounds"],1,controls.shared_rounds)
    public=integer(obj["public_reads"],0,reads)
    require(not public or public==reads,"public_scope")
    profile=Backend("codex",LIVE,"codex_ephemeral",calls,PRIVATE,
             roles=("monolith","recap","responder","notes"),
             max_output=max(output,controls.max_output))
    if target:
        profile=window(profile,target)
    return Grant(uid(obj["id"]),(end-limits.COMMIT_SECONDS)*1000,
             (end-now-limits.COMMIT_SECONDS)*1000,calls,"codex",(profile,),mode="active",
             policy_version="compat.2",purpose="private",receive=output,
             scheduling=Scheduling().window(target) if target else Scheduling(),
             ordinary_receive=controls.max_output,effort=controls.autonomous_effort,
             ordinary_effort=controls.ordinary_effort,inactivity_ms=idle*1000,
             rounds=rounds,rest_ms=controls.rest_seconds*1000,paired_dm=True,
             coalesce_ms=obj["coalesce_ms"],reply_parts=obj["reply_parts"],
             followups=obj["followups"],initiative_limit=obj["initiative_limit"],web_reads=public)


def authorize(p, adoption, raw):
    require(p.real and not os.geteuid() and p.info["profile"]==LIVE and
            hashed(p.info)==adoption["guard_digest"],"owner")
    obj=parse(raw,2048)
    g=validate(obj,adoption,p.info["profile"],p.controls,p.started,
               policy_installed=os.path.lexists(limits.PATH),reads=web_gate.grant(p.base,p.info))
    require(not os.path.lexists(p.base/("v2-"+g.id)),"period_used")
    p.limit,p.requests=g.rounds,g.calls
    p.until=obj["until"]
    p.deadline=min(p.deadline,p.elapsed()+p.until-p.clock())
    return g


def describe(grant):
    return dict(mode="preflight-terra",grant=grant.id,policy=grant.fingerprint,
                until=grant.until_ms//1000+limits.COMMIT_SECONDS,provider="codex",
                requests=grant.calls,model=grant.profiles[0].model,concurrency=1,
                context_target_tokens=grant.profiles[0].target,
                input_frame_bytes=grant.profiles[0].wire_bytes,
                configured_profiles=[dict(provider=p.provider,target_tokens=p.target,
                     verified_window_tokens=getattr(p,"verified_window_tokens",None),
                     mode=p.mode,output_ceiling=p.max_output) for p in grant.profiles],
                roles={k:grant.choices("codex",k) for k in ("responder","monolith")
                       if k in grant.enabled_roles("codex")},
                public_reads=grant.web_reads,reply_parts=grant.reply_parts,followups=grant.followups,
                initiative_limit=grant.initiative_limit,paired_only=True,started=False,
                new_calls=0,new_effects=0,network_checked=False,ok=True,automatic_resume=False)
