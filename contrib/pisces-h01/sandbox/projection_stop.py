"""Operator-only continuation after a discarded first private wake.

Never replay a submission or promote discarded data to experience. All the
charges are spent. A message claim, an ambiguous write, any other error, a
later wake or an expired grant is ineligible. No timer or automatic restart.
"""
from __future__ import annotations

import os
from pisces_h01 import library, limits, native_model
from pisces_h01.codec import fields, hashed, number, require
from pisces_h01.config import private
from . import interval, night_review, slack_pair, vault


def proof(path, state, guard):
    """Recomputed on each status read against the immutable failed segment."""
    require(state.get("direct") is True and state["priority"] and not state["active"]
            and state.get("closed") and not state.get("abandoned") and
            state["closed"]["reason"]=="interrupted" and state["completed"]==0
            and state["attempted"]==1 and state["limit"]>1 and
            not state["private_dm"]["received"] and not state["totals"]["calls"] and
            not state["sent_external"] and state.get("issue"),"not_projection_stop")
    fields(guard,("previous","attempted"))
    issue=fields(state["issue"],("category","controller","requested_effort","max_output","submitted"))
    n=number(state["reserved"],1,state["requests"]-native_model.CALLS,integer=True)
    controller=native_model.failure_report(issue["controller"])
    require(issue["category"]=="trial_failed" and controller["phase"]=="projection"
            and controller["category"]=="missing_receipt" and controller["paused"]==1
            and controller["reserved"]==n and issue["submitted"]==(n if state["real"] else 0)
            and issue["requested_effort"] in limits.EFFORTS,"different_failure")
    number(issue["max_output"],1,limits.SHARED_OUTPUT,integer=True)
    begin=fields(interval.read(path,"begin-01"),("start","session"))
    window=library.validate_window(begin["session"])
    end=state["closed"]["ended"]
    require(guard["previous"]==state["previous"] and
            state["start"]<=begin["start"]<=guard["attempted"]<=end<state["until"]
            and window["round"]==1 and window["limit"]==state["limit"]
            and window["requests_left"]==state["requests"]
            and window["rest_seconds"]==state["rest_seconds"],"different_window")
    poll=fields(interval.read(path,"last-poll"),("count","start","finished","decision","calls"))
    require(poll["decision"]=="no-new-message" and poll["calls"]==0 and
            state["start"]<=poll["start"]<=poll["finished"]<=end and
            poll["count"]==state["private_dm"]["polls"]>0, "uncertain_message")
    names={"grant","closed","begin-01","last-poll","interruption"}
    times=[]
    at=guard["attempted"]
    for i in range(1,n+1):
        name=f"call-{i:03}"
        call=fields(interval.read(path,name),("round","at"))
        require(call["round"]==1 and at<=call["at"]<=end,"uncertain_reservation")
        times.append(call["at"])
        at=call["at"]
        names.add(name)
    require({p.name for p in path.iterdir() if not p.name.startswith("resume-")}==names,
            "mixed_receipts")
    return dict(previous=state["previous"],reserved=n,until=state["until"],ended=end,
                evidence=hashed([interval.read(path,"grant"),begin,guard,issue,times,poll,state["closed"]]))


def no_exchange(store, start):
    """A trusted channel advances its private cursor before any model work."""
    store.allowed()
    status=store.status()
    require(status["paired"] and not status["attempts"]["reserved"] and
            not any(store.root.glob(".new-*")),"uncertain_channel")
    for p in [store.creds,store.owner,store.root/"identity",*store.root.glob("reserved-*")]:
        require(private(p).stat().st_mtime < start,"changed_channel")
    for name in ("cursor","outbound","recent","initiative"):
        p=store.root/name
        if os.path.lexists(p):
            require(private(p).stat().st_mtime < start,"uncertain_message")


def inspect(slot,base,path,state,guard):
    receipt=proof(path,state,guard)
    seq=state["previous"]
    require(state["pending"] and state["resumptions"]==0 and
            vault.generation(base/"checkpoints",vault.classic_limit(base))==seq and
            not any(os.path.lexists(base/f"{k}-{seq+1:02}.json") for k in ("follow","dialog")),
            "uncertain_checkpoint")
    review=night_review.review(slot,True,measured=True,pending=guard)
    require(review["verified"] and review["closed"] and review["real"] is state["real"] and
            not review["paused"] and not review["stop_requested"] and not review["running"],
            "inactive_grant")
    rows=review["reconciled"]["measurements"]
    count=sum(x[g]["calls"] for x in rows for g in ("native","auxiliary"))
    presentations=seq+sum(interval.read(base,p.name)["presentations"]-1
                          for p in base.glob("dialog-*.json"))
    control=state["issue"]["controller"]
    require(len(rows)==seq and control["ledger"]==count+receipt["reserved"] and
            control["presentations"]==presentations+1,"uncertain_ledger")
    if state["real"]:
        with slack_pair.Store().locked() as store:
            no_exchange(store,state["start"])
    return receipt
