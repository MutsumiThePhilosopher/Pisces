"""Reconcile mixed snapshots without pretending an entire period was a v1 wake.

The operator reads manifests only. The dropped, networkless audit process
matches both immutable log prefixes. The older immutable CLI stays fenced by
its own generation/receipt checks and is not the rollback binary.
"""
from __future__ import annotations

import hashlib
import os

from pisces_h01.codec import hashed,require,uid
from pisces_h01.config import private
from pisces_h01.continuity.journal import integer
from pisces_h01.continuity.policy import Grant
from . import archive_policy,period_service,period_status

FORMAT="pisces.compatibility/1"


def anchor(data):
    return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())


def summary(entries,generation):
    groups={}
    for key in ("native","auxiliary"):
        items=[e["sample"] for e in entries if e["sample"]["group"]==key]
        data=dict(calls=len(items),efforts=[s["effort"] for s in items],request_ms=None)
        for field in ("in_tok","out_tok","think_tok"):
            values=[s[field] for s in items]
            data[field]=sum(values) if items and None not in values else None
        groups[key]=data
    return dict(checkpoint=generation,kind="continuity",unmetered=0,
                llm_s=None,exec_s=None,latency=None,**groups)


def last_seal(base):
    """Rest follows the last committed activity even when the handback is immediate."""
    newest=0
    for path in base.glob("v2-*"):
        sealed=private(path/"sealed")
        newest=max(newest,sealed.stat().st_mtime_ns//10**9+1)
    return newest


def periods(base,live,returning=None):
    """Every v2 run in a returned prefix has its own terminal and charge proofs."""
    from . import managed_period as owner
    paths=sorted(base.glob("v2-*"))
    if not paths:
        return {}
    guard=owner.read(base/"guard")
    pending,past=owner.latest(base,guard)
    require(past and not pending,"mixed_unsettled")
    require(bool(returning)==os.path.lexists(base/"continuity.owner"),"owner_not_returned")
    entries={}
    last=max(past)
    plans=[owner.read(p/"grant") for p in paths]
    children={x["previous"]:x for x in plans}
    from .period_review import linked
    from . import period_window
    for path in paths:
        plan,frame=owner.receipts(path)
        g=Grant.load(plan["authority"])
        seq=integer(plan["previous"],1,archive_policy.EXTENDED-1)+1
        result=past[seq]
        proof=result.get("compatibility")
        require(proof and proof["schema"]==FORMAT and g.paired_dm and live==(g.purpose=="private")
                and plan["original_guard"]==hashed(guard) and plan["instance"]==guard["instance"]
                and result["root"]==plan["root"] and proof["grant"]==g.id
                and not period_service.held(path/"grant") and result["stopped"]
                and (result["ok"] or live and seq in children and
                     (period_window.linked if frame["mail"]["fault"] else linked)(
                         path,plan,frame,result,children[seq]))
                and result["replay_matches"] and not result["automatic_resume"]
                and not any(result["pending"].values()) and not frame["report"]["pending"]
                and not frame["mail"]["unknown"] and (not frame["mail"]["fault"] or not result["ok"]),"mixed_unverified")
        if seq==last and returning:
            require(seq==returning["generation"] and result["root"]==returning["root"]
                    and result["digest"]==returning["continuity_digest"]
                    and proof["prefix"]==returning["prefix"] and proof["usage"]==returning["usage_anchor"]
                    and g.id==returning["last_grant"],"return_history")
        elif seq+1 not in past:
            ack=owner.read(path/"returned")
            require(ack["guard"]==hashed(guard) and ack["generation"]==seq and
                    ack["digest"]==result["digest"],"return_missing")
        reservations=list(period_status.usage_rows(path,g))
        unsubmitted=int(bool(frame.get("recovery",{}).get("outer")))
        rows=[r for r in reservations if not r["withdrawn"]]
        require(len(reservations)==frame["report"]["used"]+unsubmitted and all(r["resolved"] and
                all(r["sample"][k] is not None for k in ("in_tok","out_tok")) for r in rows),
                "accounting_required")
        measure=summary(rows,seq)
        totals={k:sum(r["sample"][k] for r in rows) for k in ("in_tok","out_tok")}
        accounts=frame["report"]["providers"]
        require(set(accounts)==set(g.backends),"provider_set")
        for key,b in g.backends.items():
            account=accounts[key]
            selected=[r for r in rows if r["provider"]==key]
            held=[r for r in reservations if r["provider"]==key]
            require(account["units"]==len(held)-(unsubmitted if key=="deepseek" else 0) and len(held)<=b.limit and not account["unsettled"] and
                    account["limit"]==b.limit and
                    all(account["known"].get(k,0)==sum(x["sample"][k] for x in selected)
                        for k in totals),"mixed_totals")
            if b.tariff:
                spent=g.flash_paid_micro or 0
                if g.flash_paid_micro is None:
                    require(sum(x["held"] for x in held)<=b.cost_cap,"mixed_charges")
                else:
                    require(account["prior"]==spent,"mixed_prior")
                for r in held:
                    require(spent+r["held"]<=b.cost_cap and r["resolved"] and
                            r["charge"] is not None and 0<=r["charge"]<=r["held"],"mixed_charges")
                    spent+=r["charge"]
                require(account["committed"]==spent,"mixed_charges")
            elif key=="codex" and g.terra_spent is not None:
                from pisces_h01.continuity.policy import TERRA_TOTAL,TERRA_HOLD
                spent=g.terra_spent
                for r in held:
                    require(spent+TERRA_HOLD<=TERRA_TOTAL and r["resolved"],"mixed_tokens")
                    if not r["withdrawn"]:
                        spent+=sum(r["sample"][k] for k in totals)
                require(account["prior"]==g.terra_spent and account["tokens"]==spent<=TERRA_TOTAL
                        and account["max_tokens"]==TERRA_TOTAL,"mixed_tokens")
        entries[seq]=dict(state="continuity",checkpoint=seq,real=live,root=plan["root"],
            previous=plan["prefix"],prefix=proof["prefix"],usage=proof["usage"],
            measure=measure,reserved=len(rows),**totals)
    return entries


def verify_unprivileged(record,prior,step,previous,data,root,usage,prev_usage):
    require(os.geteuid() and record["root"]==uid(root) and data.startswith(previous) and
            record["previous"]==anchor(previous) and record["prefix"]==anchor(data) and
            usage.startswith(prev_usage) and record["usage"]==anchor(usage),"mixed_prefix")
    require(prior and step["mode"]=="actual" and step["identity_id"]==step["branch_id"]==root
            and step["producer"]=="operator" and step["payload"]["edition"]==record["checkpoint"]
            and step["payload"]["draft"]==prior["payload"]["draft"]
            and prior["step_id"] in step["causal_refs"],"mixed_shelf")
