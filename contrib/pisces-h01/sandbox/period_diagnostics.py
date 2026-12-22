"""Operator readouts. Use the control receipts or a replayed, sealed image, never live HOME."""
from __future__ import annotations

from pathlib import Path
import tempfile

from pisces_h01.codec import canonical,hashed,one,require,uid
from pisces_h01.continuity.diagnostics import VIEWS
from pisces_h01.continuity.journal import digest,integer
from pisces_h01.continuity.policy import TERRA_HOLD,TERRA_TOTAL
from pisces_h01.continuity.providers.codex_session import Codex
from pisces_h01.continuity.providers.compat import Ephemeral
from pisces_h01.continuity.providers.deepseek import DeepSeek
from . import managed_period as owner,period_status as status,vault

NOW=("budget","providers","capabilities","units")
OPTIONS=tuple("--"+k for k in (*VIEWS,*NOW))
SELECT=tuple("--"+k for k in VIEWS if k not in ("threads","replay"))


def current(data,op):
    path,info,g=data
    rows=list(status.usage_rows(path,g))
    if op=="units":
        return dict(limit=64,total=len(rows),items=[dict(request=x["id"],n=x["ordinal"],
             role=x["sample"]["role"],provider=x["provider"],start=x["start"],end=x["end"],
             state=x["sample"]["state"]) for x in rows[-64:]])
    providers={}
    for key,b in g.backends.items():
        here=[x for x in rows if x["provider"]==key]
        paid=[x for x in here if x["resolved"] and not x["withdrawn"]]
        measured=[x for x in paid if all(x["sample"][k] is not None for k in ("in_tok","out_tok"))]
        pending=sum(not x["resolved"] for x in here)
        unknown=len(paid)-len(measured)
        if op=="budget":
            lane=dict(allocated=len(here),limit=b.limit,resolved=len(paid),unresolved=pending,
                      withdrawn=sum(x["withdrawn"] for x in here),unknown_usage=unknown,
                      cache=status.cache_totals(here),
                      measured={k:sum(x["sample"][k] for x in measured if x["sample"][k] is not None)
                      if any(x["sample"][k] is not None for x in measured) else None
                      for k in ("in_tok","out_tok","think_tok")})
            if b.tariff:
                known=sum(x["charge"] for x in here if x["charge"] is not None)
                reserved=sum(x["held"] for x in here if x["charge"] is None)
                prior=g.flash_paid_micro or 0
                lane.update(prior_micro=prior,unknown_price=sum(x["charge"] is None for x in paid),
                    settled_micro=known,held_micro=reserved,committed_micro=prior+known+reserved,
                    quoted_cap_micro=b.cost_cap,tariff="CNY.peak",provider_hard_cap_verified=False,
                    max_next_micro=b.price(b.max_input,b.max_output),
                    applicable_limit="shared_calls_and_amount" if g.flash_paid_micro is not None else "calls_and_amount")
            else:
                lane.update(provider_charge=None,provider_hard_cap_verified=False)
                if g.terra_spent is not None:
                    tokens=sum(x["sample"]["in_tok"]+x["sample"]["out_tok"] for x in measured)
                    lane.update(prior_tokens=g.terra_spent,settled_tokens=tokens,
                        held_tokens=(unknown+pending)*TERRA_HOLD,token_cap=TERRA_TOTAL,
                        committed_tokens=g.terra_spent+tokens+(unknown+pending)*TERRA_HOLD)
        else:
            # Evidence in this epoch is separate from vendor documentation or a mock.
            evidence=[owner.read(path/("receipt-%03d"%x["ordinal"])) for x in measured]
            witnesses=[r for r in evidence if r["state"]=="completed"]
            ds=key=="deepseek"
            personal=g.purpose=="private"
            roles=g.enabled_roles(key)
            lane=dict(model=b.model,mode=b.mode,roles=list(roles),domains=list(b.domains),
                adapter=DeepSeek.version if ds else Ephemeral.version if b.mode=="codex_ephemeral"
                        else Codex.version,
                reference="migration/deepseek-catalog.json" if ds else "migration/codex-schema.json",
                reference_scope="documented" if ds else "schema_only",
                reference_features=["stream","tools","history_with_tools","effort"] if ds else
                    ["thread/start","thread/resume","turn/start","turn/steer","turn/interrupt"],
                unverified=["remote_cancel","effective_effort"] if ds else
                    ["remote_cancel","semantic_steer","persistent_recovery"],
                completed=len(witnesses),evidence=("measured_private" if personal else "synthetic")
                    if witnesses else "unobserved",effort_acknowledged=sum(r.get("effort_basis")
                    in ("verified","request_ack") for r in witnesses),
                requested={role:g.choices(key,role) for role in roles},
                stream_observed=bool(ds and any((r.get("protocol") or {}).get("counts",{}).get("frames",0)>1
                                                 for r in witnesses)),
                tool_feedback_observed=bool(ds and any((r.get("protocol") or {}).get("manifest",{}).get("tools",0)
                                                       for r in witnesses)),
                volatile_seconds=b.buffer_seconds,steering_enabled=g.steering,
                resume_enabled=b.mode=="codex_session" and b.checkpoint_seconds>0,
                remote_cancel="unverified",cross_provider_protocol=False,
                limitation="boundary_only" if not g.steering else "requires_terminal_proof")
        providers[key]=lane
    return dict(providers=providers,shared_limit=g.calls,shared_reserved=len(rows),
                until=integer(info.get("carry",{}).get("until",info["end"])),
                concurrency=g.max_outstanding,auto_fallback=False)


def read(slot,op,selector=None):
    one("--"+op,OPTIONS)
    if selector is not None:
        require("--"+op in SELECT,"unexpected_selector")
        uid(selector)
    base,guard=vault.layout(slot)
    live=status.current(base,guard)
    require(live,"no_continuity_owner")
    path,info,g=live
    live_owner=status.locked(base,path) and not (path/"sealed").exists()
    out=dict(ok=True,mode=op,live_owner=live_owner,new_calls=0,new_effects=0,automatic_resume=False)
    if op in NOW:
        return dict(out,scope="latest_grant",grant=g.id,data=current(live,op))
    # The writer can still be working. Select only a committed generation,
    # mounted read-only. A concurrent rename rejects this observation.
    seq=integer(info["previous"],1)+int((path/"sealed").exists())
    from pisces_h01.config import private
    reports=[]
    for d in base.glob("v2-*"):
        private(d,True)
        if (d/"sealed").exists() and owner.read(d/"sealed")["generation"]==seq:
            reports.append(d)
    require(len(reports)==1,"no_verified_snapshot")
    origin,=reports
    frm,closed=owner.receipts(origin)
    seal=owner.read(origin/"sealed")
    require(frm["original_guard"]==hashed(guard)==info["original_guard"] and
        frm["instance"]==info["instance"]==guard["instance"] and
        frm["previous"]+1==seq and frm["root"]==info["root"]==seal["root"] and
        seal["digest"]==closed["digest"] and seal["replay_matches"] and seal["stopped"]
        and (origin==path or info["previous_digest"]==closed["digest"]),"snapshot_mismatch")
    with tempfile.TemporaryDirectory(prefix="h01-report-",dir="/tmp") as scratch:
        target=Path(scratch)/"image"
        owner.provision(target)
        data=owner.execute(target,base,guard,"diagnose",generation=seq,operation=op,selector=selector,
                   state=digest(closed["digest"]),root=uid(seal["root"]),epoch=closed["epoch"])
    require(len(canonical(data).encode())<65536,"diagnostic_size")
    return dict(out,scope="last_verified_checkpoint",generation=seq,active_included=False,
                grant=uid(closed["grant"]),data=data)
