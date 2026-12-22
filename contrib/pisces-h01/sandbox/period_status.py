"""Operator-only v2 health. No HOME reads, request bodies or control path from the web.

An untrusted observation can never become a lease. The optional pulse and
display cache are not consulted by the gateway, recovery or replay.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import fcntl
import os
import time

from pisces_h01.codec import canonical, hashed, millis, one, require, uid
from pisces_h01.config import private, write_private
from pisces_h01.continuity.journal import integer
from pisces_h01.continuity.policy import Grant
from . import period_service, slack_pair, vault

PHASES=("waiting","draining","cancelling","provider","submitting","tool","native","rest",
        "quiet","expired","time_margin","budget","rounds","stop","drain","pause","force",
        "ownership_loss","reconciliation_required","operator_stop","not_admitted",
        "controller_error","feedback_interrupted","segment_failed","monolith_stopped","role_stopped","recovered","unknown")
ROLES=("monolith","recap","responder","notes",None)
FINISH=("local_final","budget","drain","yield","output_limit","stale","failed","revoked","cancelled",
        "unknown","rejected","time_margin","completed","proposal_rejected")
COUNTS=("started","ended","exploratory","tools","mailbox","queued","projection","unanswered")
MAIL=("polls","received","last_poll","fault","unknown")


def label(s, allowed):
    return s if s in allowed else "unknown"


def safe_card(card):
    from monitor import readout
    view=readout.recheck(card)
    view["notes"]=readout.fit(view["notes"],3200)
    view["activities"]={k:integer(card["activities"][k],0,100000)
                        for k in ("thought","observation","shell-output","h01.request")}
    return view


def read_card(native, run):
    """Sealed non-root side. Only the just-finished autonomous run is eligible."""
    from monitor import readout
    run=uid(run)
    rows=[]
    for x in reversed(native.rows()):
        if x.get("type")=="shellm-run" and x["step_id"]==run:
            rows.append(x)
            break
        if x.get("run_id")==run or x.get("type")=="h01" and x.get("kind") in readout.SIGNS:
            rows.append(x)
    rows.reverse()
    proj=readout.products(rows,limit=3200)
    proj["activities"]={k:sum(x["type"]==k and x.get("run_id")==run for x in rows)
                        for k in ("thought","observation","shell-output","h01.request")}
    return safe_card(proj)


async def project(port, grant, epoch, native, stretch, index):
    try:
        require(stretch.role=="monolith" and stretch.run,"run")
        view=await asyncio.to_thread(read_card,native,stretch.run)
        await port.send("display",grant=grant,epoch=epoch,index=index,segment=stretch.id,
                        finish=label(stretch.finish,FINISH),card=view)
    except Exception:
        # Optional projection. No retry, fallback text source or control authority.
        return


class Pulse:
    def __init__(self,authority):
        self.a=authority
        self.state={}
        self.next=0
        self.sequence=0

    async def display(self,row):
        try:
            i=integer(row["index"],self.sequence+1,self.a.grant.rounds)
            record=dict(grant=self.a.grant.id,index=i,segment=uid(row["segment"]),at=millis(),
                        finish=one(row["finish"],FINISH),card=safe_card(row["card"]))
            require(len(canonical(record).encode())<32768,"card_limit")
            self.sequence=i
            await asyncio.to_thread(self.a.p.record,f"display-{i:03}",dict(record,proof=hashed(record)))
        except Exception:
            return

    def update(self,row):
        now=millis()
        self.state={k:integer(row[k]) for k in COUNTS}
        for k in ("nominations","reflections","comparisons"):
            if k in row:
                self.state[k]=integer(row[k])
        self.state.update(phase=label(row["phase"],PHASES),role=label(row["role"],ROLES),
                          due=now+integer(row["rest_ms"]) if row["rest_ms"] else 0,
                          failures=len(row["failures"]),changed=now)
        self.next=0

    async def write(self,final=False):
        a=self.a
        if not final and time.monotonic()<self.next:
            return
        self.next=time.monotonic()+3
        try:
            now=millis()
            m,item=a.mail,a.active
            data=dict(self.state,at=now,grant=a.grant.id,drain=a.draining,
                computing=bool(item and item.presented and not item.stopped),
                current=a.p.used if item else 0,progress=item.last if item else 0,
                focus_thread=uid(item.e["thread"]) if item else None,
                web=len(a.web.seen) if a.web else 0,done=final,
                mail={k:getattr(m,k) for k in MAIL} if m else {})
            if a.web and hasattr(a.web,"guides"):
                data.update(web_guides=a.web.guides,web_fetched=a.web.fetched,
                            web_ok=a.web.ok,web_ready=bool(a.web.filter.process is not None
                            and a.web.filter.process.poll() is None))
            await asyncio.to_thread(slack_pair.atomic,a.p.path/"pulse",canonical(data).encode())
        except Exception:
            return


def current(base,guard):
    from .managed_period import HANDOVER,read
    if not os.path.lexists(base/"continuity.owner"):
        return None
    mark=read(base/"continuity.owner")
    require(mark==read(base/"incomplete") and mark["schema"]==HANDOVER and
            mark["guard"]==hashed(guard),"mixed_ownership")
    periods={}
    for path in base.glob("v2-*"):
        private(path,True)
        info=read(path/"grant")
        n=integer(info["previous"],1)
        require(info["original_guard"]==mark["guard"] and info["root"]==mark["root"]
                and n not in periods and info["schema"]==HANDOVER,"grant_history")
        periods[n]=(path,info)
    require(periods,"handover_missing")
    path,info=periods[max(periods)]
    grant=Grant.load(info["authority"])
    require(path.name=="v2-"+grant.id,"wrong_path")
    return path,info,grant


def locked(base,path):
    return period_service.held(base/"guard") and period_service.held(path/"grant")


@contextmanager
def mail_section(path,*,maintenance=False):
    """Interlock only elective handoffs with live DM transactions.

    A shared lock spans the operator-side poll, validation or send, including
    the interval before and after the HTTP call. The lock contains no data.
    Halt and unconditional drain never acquire it.
    """
    fd=os.open(private(path,True),os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB if maintenance else fcntl.LOCK_SH)
        except BlockingIOError:
            require(False,"mail_in_progress")
        yield
    finally:
        os.close(fd)


def after_input(path,now):
    edge=path/"mail-edge"
    if os.path.lexists(edge):
        require(now-private(edge).stat().st_mtime_ns//1000000>=15000,"mail_in_progress")


def maintenance_ready(view,units,now):
    """A display signal can veto a handoff. It can never permit a send."""
    m,c=view["messages"],view["counters"]
    require(view["active"] and view["eligible"] and view["linked"] and
            not view["drain_requested"] and not view["stop_requested"] and
            view["last_poll"] and 0<=now//1000-view["last_poll"]<=12 and
            not (m["fault"] or m["unknown"] or m["unconfirmed"] or
                 c["unanswered"] or c["mailbox"] or c["queued"] or c["tools"]) and
            view["role"] not in ("responder","notes"),"mail_in_progress")
    for unit in units:
        if unit["sample"]["role"] in ("responder","notes"):
            require(unit["resolved"] and unit["end"] and now-unit["end"]>=15000,"mail_in_progress")


def control(slot,op):
    """Controls are scoped to one currently held epoch. No sticky state on the next period."""
    base,guard=vault.layout(slot)
    now=current(base,guard)
    if op=="status":
        if not now:
            return dict(mode="compat",ok=True,owner="compat",automatic_resume=False)
        return snapshot(base,now)
    if op=="drain-quiet":
        require(now and locked(base,now[0]),"no_active_period")
        path,info,g=now
        with mail_section(path,maintenance=True):
            require(locked(base,path) and current(base,guard)[0]==path,"no_active_period")
            stamp=millis()
            after_input(path,stamp)
            maintenance_ready(snapshot(base,now),usage_rows(path,g),stamp)
            return mark(base,now,"drain")
    return mark(base,now,op)


def mark(base,now,op):
    one(op,("drain","halt"))
    require(now and period_service.held(base/"guard"),"no_active_period")
    path,info,g=now
    if g.terra_spent is not None and g.purpose=="private":
        carry=info["carry"]
        folder=private(base/("span-"+uid(carry["span"])),True)
        from .managed_period import read
        authority=read(folder/"authority")
        require(not os.path.lexists(folder/"closed") and
                hashed(authority["terms"])==authority["stamp"]==carry["authority"]
                and authority["terms"]["id"]==carry["span"],"no_active_period")
        if not os.path.lexists(folder/op):
            write_private(folder/op,b"")
            vault.sync_dir(folder)
        private(folder/op)
    else:
        require(locked(base,path) and not (path/"drained").exists(),"no_active_period")
    marker=path/op
    if not os.path.lexists(marker):
        write_private(marker,b"")
        vault.sync_dir(path)
    private(marker)
    return dict(mode=op,ok=True,requested=True,stopped=False,automatic_resume=False)

def usage_rows(path,g):
    """Always count an unfinished reservation. Never invent its usage."""
    from .managed_period import read
    recovered=None
    if (path/"drained").exists():
        recovered=read(path/"drained").get("recovery",{}).get("outer")
    for i in range(1,g.calls+1):
        ticket=path/f"reservation-{i:03}"
        if not ticket.exists():
            return
        b=read(ticket)
        require(b["grant"]==g.id and b["ordinal"]==i and b["policy"]==g.fingerprint,"binding")
        rid=uid(b["request"])
        role=one(b["role"],ROLES)
        result=path/f"receipt-{i:03}"
        at=integer(b.get("at",ticket.stat().st_mtime_ns//1000000))
        receipt=read(result) if result.exists() else {}
        local=bool(recovered and recovered["ordinal"]==i)
        if local:
            require(not receipt and recovered["request"]==rid and recovered["stamp"]==hashed(b),
                    "unsubmitted_proof")
        if receipt:
            require(receipt["request"]==rid and receipt["grant"]==g.id and
                    receipt["provider"]==b["provider"] and receipt["model"]==b["model"],
                    "receipt_binding")
        from pisces_h01.continuity.ledger import usage,TERMINALS
        counts=usage(receipt.get("usage")) or {}
        end=result.stat().st_mtime_ns//1000000 if receipt else None
        resolved=bool(local or receipt and receipt["state"]!="unknown" and
                      receipt["harness_end"] and receipt["remote_end"])
        withdrawn=local or bool(resolved and receipt.get("reason")=="changed_before_send" and
                    receipt["state"]=="rejected" and receipt.get("calls")==0 and not counts)
        sample=dict(group="native" if role in ("monolith","responder") else "auxiliary",
                    effort=one(b["effort"],("high","max")),role=role,
                    request_ms=max(0,end-at) if end is not None else None,
                    state="not_submitted" if withdrawn else one(receipt["state"],TERMINALS) if receipt else "pending",
                    **{k:counts.get(k) for k in ("in_tok","out_tok","think_tok",
                                                "cached","uncached","cache_write")})
        if g.managed_image and role=="monolith" and "owl_workspace" in b:
            require(type(b["owl_workspace"]) is bool,"image_observation")
            sample["owl_workspace"]=b["owl_workspace"]
        detail=receipt.get("protocol") or {}
        size=detail.get("capacity") or {}
        if g.native_history and size:
            sample.update(context=integer(size["effective_tokens"],1,524288),
                          estimated_input=integer(size["input_tokens"]),
                          reserved_output=integer(size["reserved_output_tokens"]),
                          margin=integer(size["framing_tokens"])+integer(size["uncertainty_tokens"]))
        reason=detail.get("rollover")
        if reason in ("segment_age","scope_changed","expired","context_boundary","feedback_incomplete",
                      "compaction","retention_expired","source_withdrawn","transport_uncertain",
                      "world_source_revised","recall_source_revised"):
            sample.update(rebuilt=reason)
        provider=one(b["provider"],g.backends)
        profile=g.backends[provider]
        require(b["model"]==profile.model and role in g.enabled_roles(provider) and
                b.get("held")==profile.price(profile.max_input,b["receive"]),"provider_receipt")
        charge=0 if withdrawn and profile.tariff else None
        if resolved and {"in_tok","out_tok","cached"}<=counts.keys():
            charge=profile.price(counts["in_tok"],counts["out_tok"],counts["cached"])
        yield dict(ordinal=i,id=rid,segment=uid(b.get("segment",rid)),start=at,end=end,withdrawn=withdrawn,
                   provider=provider,held=b.get("held"),charge=charge,
                   cap=integer(b["receive"]),idle=integer(b["inactivity_ms"]),
                   resolved=resolved,sample=sample)


def cache_totals(rows):
    # Divide only over requests with both figures. Never impute missing hits.
    known=[r["sample"] for r in rows if r["sample"].get("in_tok") and
           r["sample"].get("cached") is not None and not r["withdrawn"] and r["resolved"]]
    parts={}
    for k in ("in_tok","cached","uncached","cache_write"):
        parts[k]=sum(s[k] for s in known) if known and all(s.get(k) is not None for s in known) else None
    return dict(**parts,known=len(known),unknown=sum(not r["withdrawn"] for r in rows)-len(known),
                fraction=parts["cached"]/parts["in_tok"] if known else None)


def messages(path,g,pulse,*,presentations=None):
    from .managed_period import read
    from collections import Counter
    stats=Counter()
    per={}
    confirmed=set()
    for attempt in path.glob("mail-attempt-*"):
        record=read(attempt)
        key=uid(record["key"])
        op=one(record["purpose"],("answer","reply","share"))
        require(attempt.name=="mail-attempt-"+key and record["grant"]==g.id,"outbox_binding")
        receipt=path/("mail-receipt-"+key)
        status="unconfirmed"
        if receipt.exists():
            result=read(receipt)
            require(result["key"]==key and result["grant"]==g.id,"post_binding")
            status=one(result["status"],("delivered","simulated","skipped","failed","unconfirmed"))
        stats[status]+=1
        if status in ("delivered","simulated"):
            stats[op]+=1
            confirmed.add(key)
        per.setdefault(uid(record["request"]),[]).append((op,status))
    carried=set()
    prior=None
    for view in path.glob("paired-view-*"):
        record=read(view)
        ticket=read(path/("reservation-"+view.name.split("-")[-1]))
        require(record["grant"]==ticket["grant"]==g.id and ticket["role"]=="monolith"
                and record["request"]==ticket["request"] and record["epoch"]==ticket["epoch"],
                "paired_view")
        ids={uid(x) for x in record["posts"]}
        if not ids<=confirmed and prior is None:
            from .period_echo import verified_ids
            prior=verified_ids(path,g)
        matched=ids.intersection(confirmed | (prior or set()))
        carried.update(matched)
        if presentations is not None and matched:
            presentations[uid(record["request"])]=len(matched)
    row=pulse.get("mail",{})
    m={k:stats[k] for k in ("answer","reply","share","delivered","simulated","skipped",
                          "failed","unconfirmed")}
    m.update({k:integer(row.get(k,0)) for k in ("received","polls","last_poll")})
    m["visible_posts"]=len(confirmed & carried)
    if carried-confirmed:
        m["previous_visible_posts"]=len(carried-confirmed)
    m["fault"]=row.get("fault") is True
    m["unknown"]=row.get("unknown") is True or bool(m["unconfirmed"])
    return m,per


def terra_budget(prior,isolated,measured,held):
    """A forfeited reservation reduces room but is never reported as measured usage."""
    from pisces_h01.continuity.policy import TERRA_HOLD,TERRA_TOTAL
    integer(isolated,0,prior)
    require(isolated%TERRA_HOLD==0,"hold_amount")
    data=dict(prior_tokens=prior-isolated,total_tokens=prior-isolated+measured,
              pending_tokens=held,token_limit=TERRA_TOTAL)
    if isolated:
        data["isolated_tokens"]=isolated
    return data


def snapshot(base,current_period,*,display=False):
    from .managed_period import read
    path,info,g=current_period
    active=locked(base,path)
    now=millis()
    pulse=read(path/"pulse") if (path/"pulse").exists() else {}
    require(not pulse or pulse.get("grant")==g.id,"wrong_pulse")
    closed=read(path/"sealed") if (path/"sealed").exists() else None
    if closed:
        require(closed["generation"]==info["previous"]+1 and closed["root"]==info["root"],
                "seal_mismatch")
    live=active and not closed
    age=now-integer(pulse.get("at",0))
    fresh=bool(pulse and -1000<=age<=12000 and live)
    m,posts=messages(path,g,pulse)
    entries=list(usage_rows(path,g))
    working=next((x for x in reversed(entries) if x["end"] is None),None)
    counts={k:integer(pulse.get(k,0)) for k in (*COUNTS,"failures","web")}
    phase=label((closed or {}).get("reason",pulse.get("phase","waiting")),PHASES)
    stopping=(path/"halt").exists()
    draining=bool((path/"drain").exists() or pulse.get("drain"))
    waiting=bool(live and ((path/"drained").exists() or pulse.get("done")))
    issue=bool(not active and (not closed or not closed["ok"]))
    status=("review" if issue else "stopped" if not live else "saving" if waiting else
            "ending" if stopping or draining else "stale" if not fresh else
            "dialog" if working and working["sample"]["role"] in ("responder","notes") else
            "wake" if working or counts["started"]>counts["ended"] else
            "rest" if phase=="rest" else "ready")
    progress=integer(pulse.get("progress",0))
    current=bool(fresh and working and working["ordinal"]==pulse.get("current"))
    totals={}
    for k in ("in_tok","out_tok","think_tok"):
        values=[x["sample"][k] for x in entries if x["sample"][k] is not None]
        totals[k]=sum(values) if values else None
    flags=dict(now=now//1000,mode="continuity",owner="continuity",real=g.purpose=="private",
        active=bool(live),ok=not issue,automatic_resume=False,v2=True,
        start=integer(info["start"]),until=integer(info["end"]),phase=phase,status=status,
        stop=phase if not live else None,ended=int((path/"sealed").stat().st_mtime) if closed else None,
        before=integer(info["previous"]),archived=bool(closed),rounds=g.rounds,
        initiative_limit=g.initiative_limit,
        completed=counts["ended"],requests=g.calls,reserved=len(entries),linked=g.paired_dm,
        eligible=bool(fresh and not stopping and not draining and not waiting and not m["fault"]),
        drain_requested=draining,stop_requested=stopping,computing=bool(current and pulse.get("computing")),
        progress=progress//1000 if current and progress else None,updated=integer(pulse.get("at",0))//1000,
        due=(integer(pulse.get("due",0))+999)//1000 if phase=="rest" and live else None,
        role=working["sample"]["role"] if working else None,last_poll=m["last_poll"] or None,
        messages=m,counters=counts,unresolved=sum(not x["resolved"] for x in entries),
        metered=sum(x["sample"]["out_tok"] is not None for x in entries),
        usage=totals,withdrawn=sum(x["withdrawn"] for x in entries))
    if g.managed_image:
        flags.update(owl=True,background_slots=g.scheduling.background)
    if not display:
        flags.update(active_provider=working["provider"] if live and working else None,
                     pending_request=working["id"] if working else None,
                     focus_thread=uid(pulse["focus_thread"]) if current and pulse.get("focus_thread") else None)
    if "deepseek" in g.backends:
        flags["providers"]={}
        for key,b in g.backends.items():
            rows=[x for x in entries if x["provider"]==key]
            values=[r["charge"] for r in rows]
            flags["providers"][key]=dict(model=b.model,calls=len(rows),limit=b.limit,
                monolith_receive=g.choices(key,"monolith")["receive"] if "monolith" in b.roles else None,
                reserved_micro=sum(x["held"] for x in rows) if b.tariff else None,
                estimated_micro=sum(values) if b.tariff and None not in values else None,
                cap_micro=b.cost_cap,tariff="CNY-peak" if b.tariff else None)
            flags["providers"][key].update(cache=cache_totals(rows))
        if g.flash_paid_micro is not None:
            flash=flags["providers"]["deepseek"]
            bound=g.backends["deepseek"]
            flash.update(only_amount=True,prior_paid_micro=g.flash_paid_micro,
                         max_next_micro=bound.price(bound.max_input,bound.max_output),
                         committed_micro=g.flash_paid_micro+sum(x["charge"] if x["charge"] is not None
                              else x["held"] for x in entries if x["provider"]=="deepseek"))
        if g.terra_spent is not None:
            from pisces_h01.continuity.policy import TERRA_HOLD
            measured=held=0
            for x in entries:
                if x["provider"]!="codex" or x["withdrawn"]:
                    continue
                row=x["sample"]
                if not x["resolved"] or row["in_tok"] is None or row["out_tok"] is None:
                    held+=TERRA_HOLD
                else:
                    measured+=row["in_tok"]+row["out_tok"]
            flags["providers"]["codex"].update(terra_budget(g.terra_spent,
                 info.get("carry",{}).get("isolated_tokens",0),measured,held))
        if "carry" in info:
            carry=info["carry"]
            if g.terra_spent is not None:
                flags.update(block_end=flags["until"],block=integer(carry["block"],1),
                             until=integer(carry["until"],flags["until"]))
            flags["carried"]={k:integer(carry[k]) for k in
                       ("prior_requests","prior_rounds","prior_initiatives","prior_unsubmitted",
                        "prior_flash","prior_hold","prior_peak") if k in carry}
    if display:
        from .period_cards import decorate
        decorate(flags,path,g,entries,posts,working,now)
    return flags
