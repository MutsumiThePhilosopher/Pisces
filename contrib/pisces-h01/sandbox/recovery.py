"""An explicit operator decision after a failed, unpublished native wake.

No new grant, consent, model, input, identity, network permission, recovery
daemon or extension of the original deadline. Preserve every consumed slot.
"""
from __future__ import annotations

import os
from . import interval, night_review, vault
from pisces_h01 import native_model
from pisces_h01.codec import canonical, fields, hashed, number, require


def prepare(slot, holder, live, failed_index, cutoff, public, science, *, commit):
    """Call under the original grant's exclusive lock, then take the identity lock."""
    folder=holder.path
    status=interval.state(folder)
    holder.authorize(interval.WINDOW)
    require(not status["paused"] and not status["stop_requested"] and status["running"]
            and status["real"] is live and status["until"]==cutoff==holder.end
            and status["allow_public"] is public and status.get("allow_science",False) is science,
            "original_grant_required")
    require(status["started"]==failed_index and 1<failed_index<status["planned"]
            and status["last"]["state"]=="failed" and status["completed"]>0
            and not os.path.lexists(folder/"new-receipt"),"no_failed_end")
    records=[interval.read(folder,f"pulse-{i:02}.json") for i in range(1,failed_index+1)]
    require(status["last"]==records[-1] and sum(x["reserved"] for x in records)==status["reserved"]
            and status["reserved"]<=failed_index*interval.PER_WAKE
            and status["submitted"]==(status["reserved"] if live else 0),"total_calls")
    night_review.grant_integrity(folder,status,records)
    profile="gpt-6.1-terra" if live else native_model.SIMULATED
    with vault.locked(slot,profile) as (base,_):
        require(base.parent/(base.name+".interval")==folder and not list(base.glob("dialog-*.json")),
                "identity_mismatch")
        previous=None
        ready=[]
        last_close=folder/"closed"
        continuations=0
        for i,event in enumerate(records,1):
            require(event["index"]==i and event["state"] in ("completed","partial","failed")
                    and event["scheduled"]<=event["started"]
                    and (not previous or event["scheduled"]-previous>=interval.INTERVAL),"receipt_order")
            previous=event["scheduled"]
            if event["state"]=="failed":
                night_review.interruption(event,ready,live)
                require(interval.private(last_close).stat().st_size==0,"open_segment")
                if i<failed_index:
                    note=night_review.recovered(folder,base,event,len(ready))
                    require(records[i]["scheduled"]>=note["next_slot"],"overlap")
                    last_close=folder/f"closed-{i:02}"
                    continuations+=1
                continue
            require(event["checkpoint"]==len(ready)+1 and event["draft_opening"] is (i==1)
                    and all(event[k] is True for k in ("replay","ledger","paused","presented"))
                    and event["submitted"]==(event["reserved"] if live else 0),"checkpoint_sequence")
            ready.append(event)
        require(len(ready)==status["checkpoints"]>0 and
                len(list(folder.glob("continued-*.json")))==continuations,"segment_count")
        guard=base/"incomplete"
        pending=fields(interval.read(base,"incomplete"),("attempted","previous"))
        last=records[-1]
        require(pending["previous"]==len(ready) and last["started"]<=pending["attempted"]<=last["ended"],
                "writer_guard")
        audit=night_review.inspect(slot,ready,pending=pending)
        require(audit["dialogs"]==0 and audit["metered"]==last["controller"]["ledger"]
                and audit["shell_blocks"]==last["controller"]["shell_blocks"],"usage_not_reconciled")
        now=number(int(holder.clock()),last["ended"],cutoff,integer=True)
        choices=[v for v in interval.slots(status["start"],cutoff)
                 if v>now and v>=last["scheduled"]+interval.INTERVAL]
        require(choices and len(choices)+failed_index<=status["planned"]
                and status["reserved"]+len(choices)*interval.PER_WAKE<=status["model_calls"],
                "no_future_window")
        archive=base/f"interrupted-{failed_index:02}"
        decision=folder/f"continued-{failed_index:02}.json"
        require(not any(os.path.lexists(q) for q in (
            decision,archive,folder/f"closed-{failed_index:02}")),"duplicate_recovery")
        if commit:
            holder.authorize(interval.WINDOW)
            require(interval.read(base,"incomplete")==pending and int(holder.clock())<choices[0],"guard_changed")
            # Transfer the uncommitted attempt marker into the permanent audit
            # record. No edit to the failed receipt or any checkpoint is made.
            vault.write_private(decision,canonical(dict(index=failed_index,previous=len(ready),
                failure_digest=hashed(last),guard_digest=hashed(pending),authorized_at=now,
                next_slot=choices[0])).encode())
            vault.sync_dir(folder)
            os.rename(guard,archive)
            vault.sync_dir(base)
        return failed_index,len(ready),choices[0],last["started"]
