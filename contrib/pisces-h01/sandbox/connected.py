"""One explicit handover at a quiet boundary of an existing foreground period.

The operator accounting here contains no text, address or provider prompts.
All messages and observations still pass through the original Headlong identity.
"""
from __future__ import annotations

import fcntl
import os
import time

from pisces_h01 import library, limits, native_model
from pisces_h01.codec import Fault, Rejected, fields, number, require
from pisces_h01.config import private
from . import focus, interval, night_review, slack_gate, slack_operator, slack_pair, vault

POLL=slack_gate.MIN_POLL
# Reserve time for a complete short native conversation and the operator checks.
DM_MARGIN=native_model.SECONDS+50


def interrupted_wake(base, state, prior, guard):
    """A dead writer failed on the first submission of a *private* wake.

    No checkpoint, DM claim or successful prior turn may be inferred from
    the gap. Preserve its marker and charge its reservation permanently.
    Refuse incomplete/mixed logs, later failures and interrupted replies.
    """
    end = state["closed"]
    seq = state["previous"] + state["completed"] + len(state["dialogs"])
    turn = state["completed"] + 1
    fields(guard, ("previous", "attempted"))
    issue = fields(state["issue"], ("category","submitted"), ("requested_effort","max_output"))
    if "requested_effort" in issue:
        require(issue["requested_effort"] in ("high","max"), "unknown_effort")
    if "max_output" in issue:
        number(issue["max_output"],1,native_model.OUTPUT,integer=True)
    require(end and not state["active"] and end["reason"] == "interrupted"
            and state.get("priority") and not state.get("abandoned")
            and issue["category"] == "unclassified" and issue["submitted"] == int(state["real"])
            and state["attempted"] == turn <= state["limit"]
            and state["completed"] == state["complete_rounds"] > 0
            and state["reserved"] == state["totals"]["calls"] + 1
            and guard["previous"] == seq and state["resumptions"] > 0,
            "not_private_interruption")
    begun = fields(interval.read(prior, f"begin-{turn:02}"), ("start", "session"))
    session = library.validate_window(begun["session"])
    call = fields(interval.read(prior, f'call-{state["reserved"]:03}'), ("round", "at"))
    require(session["round"] == call["round"] == turn and session["limit"] == state["limit"]
            and session["requests_left"] == state["requests"]-state["reserved"]+1
            and session["rest_seconds"] == state["rest_seconds"]
            and state["last"]["finished"] + state["rest_seconds"] <= begun["start"]
            <= guard["attempted"] <= call["at"] <= end["ended"] < state["until"]
            and not any(os.path.lexists(prior/f"{kind}-{seq+1:02}") for kind in ("input","reply"))
            and not os.path.lexists(prior/f"result-{turn:02}"), "interrupted_order")
    return seq


def first_reply(base,old):
    """Reconcile a single, pre-reserved foreground DM handled during handover.

    The previous period has already closed. A manually authorized one-reply
    operation may have committed the very next checkpoint before this process
    took the slot lock. Do not import arbitrary earlier messages or re-send it.
    """
    folder=base/f'period-{old["previous"]:02}'
    if not os.path.lexists(folder/"first-private"):
        return None
    claim=fields(interval.read(folder,"first-private"),("start","prior","reserved","checkpoint"))
    index=old["last"]["checkpoint"]+1
    require(claim["prior"]==old["reserved"] and claim["reserved"]==native_model.CALLS
            and claim["prior"]+claim["reserved"]<=old["requests"] and
            claim["checkpoint"]==index and old["closed"]["ended"]<=claim["start"]
            and claim["start"]+native_model.SECONDS<=old["until"],"handover_lease")
    path=private(base/f"dialog-{index:02}.json")
    receipt=interval.read(base,path.name)
    at=int(path.stat().st_mtime)
    require(receipt["state"]=="dialog" and receipt["checkpoint"]==index
            and receipt["real"] is old["real"] and receipt.get("slack") in slack_gate.OUTCOMES
            and receipt["submitted"]==(receipt["reserved"] if old["real"] else 0) and
            0<receipt["reserved"]<=claim["reserved"] and claim["start"]<=at<=old["until"],
            "handover_receipt")
    return dict(start=claim["start"],finished=at,checkpoint=index,calls=receipt["reserved"],
                used=claim["prior"]+receipt["reserved"],submitted=receipt["submitted"],
                decision=receipt["slack"],in_tok=receipt["in_tok"],out_tok=receipt["out_tok"])


class Connected(focus.Period):
    """Retain a single writer across both types of native work, even during rest."""
    def __init__(self,slot,base,info,*,real,clock=time.time,elapsed=time.monotonic,priority=False,
                 resume=False, recover=False):
        require(type(priority) is bool and type(resume) is bool and (priority or not resume),"resume_mode")
        require(type(recover) is bool and (not recover or resume), "recover_mode")
        super().__init__(slot,base,info,real=real,clock=clock,elapsed=elapsed)
        old=focus.status(slot,detailed=True,original=not priority)
        require(old.get("closed") and old["real"] is real and not old["active"], "closed_required")
        self.guard = None
        self.abandoned = old.get("abandoned",0)
        if not recover:
            require(not old["pending"] and not old["issue"] and old["completed"]>0 and
                    old["completed"]+self.abandoned==old["attempted"] and
                    old["completed"]==old["complete_rounds"] and
                    old["totals"]["calls"]+self.abandoned==old["reserved"]
                    and old["closed"]["reason"]==("operator_pause" if real else "offline"),
                    "clean_pause_required")
        self.path=self.base/f'period-{old["previous"]:02}'/"connected"
        self.inbox=slack_gate.Inbox() if priority else None
        if priority:
            require("private_dm" in old and old.get("priority") is resume and
                    old["private_dm"]["received"]==len(old["dialogs"]),"joined_only")
            self.path=self.path/"priority"
            if resume:
                # The preceding writer's sealed receipts stay immutable. A
                # manual software handover can spend only the original grant.
                nxt=number(old["resumptions"]+1,1,vault.WAKE_CHECKPOINTS,integer=True)
                if recover:
                    require(old["pending"] and nxt>1, "missing_guard")
                    self.guard = interval.read(base,"incomplete")
                    seq = interrupted_wake(base, old, self.path/f"resume-{nxt-1:02}", self.guard)
                    require(self.seq==seq and not any(os.path.lexists(base/f"{k}-{seq+1:02}.json")
                            for k in ("follow","dialog")), "uncertain_checkpoint")
                    night_review.authorize_dialog(slot,real,seq,pending=self.guard)
                    self.abandoned += 1
                self.path=self.path/f"resume-{nxt:02}"
        first=first_reply(base,old) if not priority else None
        prior_dm=len(old.get("dialogs",[]))+int(bool(first))
        require(self.seq==old["previous"]+old["completed"]+prior_dm,"unexpected_checkpoint")
        self.seq=old["previous"]+prior_dm
        self.index=self.completed=old["completed"]
        self.limit=old["limit"]
        self.requests=old["requests"]
        self.rest=old["rest_seconds"]
        self.used=first["used"] if first else old["reserved"]
        self.started,self.until=old["start"],old["until"]
        require(old["last"]["finished"]<=old["closed"]["ended"]<=clock()<self.until and
                (not first or first["finished"]<=clock()) and
                self.until-self.started<=self.controls.shared_seconds and self.limit<=self.controls.shared_rounds
                and self.requests<=self.controls.shared_requests and self.rest>=self.controls.rest_seconds,
                "outside_period")
        self.deadline=elapsed()+(self.until-clock())
        self.due=elapsed()+max(0,old["last"]["finished"]+self.rest+1-clock())
        if recover:
            self.due=max(self.due,elapsed()+old["closed"]["ended"]+self.rest+1-clock())
        self.poll_due=elapsed()
        self.initial=dict(continued=int(clock()),completed=self.completed,reserved=self.used,
                          previous=old["previous"],until=self.until,real=real)
        self.dialog=None
        self.received=prior_dm
        self.rehearsed=int(bool(first))
        self.polls=0

    def allowed(self,seq):
        # A last permitted request is allowed to finish, never to start another request.
        require(self.active and self.cause() in ("","requests") and self.left()>10 and
                self.index==self.completed and seq==self.seq+self.completed
                and seq<vault.WAKE_CHECKPOINTS,"period_stopped")

    def begin_dialog(self,seq,*,wait_ms=None):
        self.allowed(seq)
        require(self.dialog is None and self.left()>=native_model.SECONDS and
                self.used+native_model.CALLS<=self.requests,"period_capacity")
        self.dialog=dict(checkpoint=seq+1,start=int(self.clock()),previous=self.used)
        if wait_ms is not None:
            self.dialog["queue_ms"]=number(wait_ms,0,focus.SECONDS*1000,integer=True)
        self.record(f"input-{seq+1:02}",self.dialog)

    def reserve_dialog(self,seq):
        self.allowed(seq)
        require(self.dialog and not self.cause() and self.left()>=130 and
                self.used-self.dialog["previous"]<native_model.CALLS,"period_stopped")
        self.used+=1
        self.record(f"call-{self.used:03}",dict(dialog=seq+1,at=int(self.clock())))
        self.allowed(seq)

    def finish_dialog(self,seq,report):
        r=report["result"]
        require(self.dialog and self.dialog["checkpoint"]==seq+1 and
                r["calls"]==self.used-self.dialog["previous"] and
                report["provider_turns"]==(r["calls"] if self.real else 0) and
                r["ledger_matches"] and r["replay_matches"] and r["paused"] and r["stopped"],
                "private_ledger")
        result=dict(checkpoint=seq+1,finished=int(self.clock()),calls=r["calls"],used=self.used,
                    submitted=report["provider_turns"],retries=report["client_retries"],
                    decision=r["slack"],**r["usage"])
        self.record(f"reply-{seq+1:02}",result)
        self.dialog=None
        self.seq+=1
        self.received+=1
        self.rehearsed+=1

    def poll(self):
        self.polls+=1
        started=int(self.clock())
        prior=self.used
        delay=0
        try:
            result=slack_operator.operate(self.slot,"reply",live=self.real,period=self)
            status=result["decision"]
        except (Fault,Rejected) as exc:
            # Unsuccessful transport checks do not invent a message or excuse a
            # failed inference. Only a pre-claim transport failure can be ignored.
            reason=str(exc)
            if (self.used!=prior or self.dialog or (self.base/"incomplete").exists() or
                    reason not in ("slack_busy","slack_disabled","slack_unconfirmed",
                                   "slack_ratelimited","cooldown","history_gap")):
                raise
            status=reason
            delay=max(POLL,getattr(exc,"delay",0)) if reason!="cooldown" else 2
        receipt=dict(start=started,finished=int(self.clock()),decision=status,calls=self.used-prior)
        if self.inbox is not None:
            now=self.elapsed()
            last=self.inbox.last_attempt
            self.poll_due=max(now+max(.02,delay),(last if last is not None else now)+slack_gate.INTERNAL_POLL+.05)
            # One replaceable local counter for idle polls, no persistent chat
            # content or extra credential, and no trajectory or model wake.
            slack_pair.atomic(self.path/"last-poll",focus.canonical(dict(count=self.polls,**receipt)).encode())
        else:
            self.poll_due=self.elapsed()+max(1,delay,POLL+1-max(0,self.clock()-started))
            self.record(f"poll-{self.polls:03}",receipt)
        return dict(poll=self.polls,decision=status,submitted=self.used-prior if self.real else 0,
                    reserved=self.used)

    def run_joined(self,wake,*,emit,wait=time.sleep,offline_rounds=0):
        number(offline_rounds,0,2,integer=True)
        require(not self.active and not self.cause() and not os.path.lexists(self.path)
                and self.left()>=DM_MARGIN and self.used+native_model.CALLS<=self.requests,
                "cannot_join_period")
        night_review.authorize_dialog(self.slot,self.real,self.seq+self.completed,pending=self.guard)
        if self.real:
            with slack_pair.Store().locked() as store:
                store.verify()
        self.path.mkdir(mode=0o700)
        vault.sync_dir(self.path.parent)
        self.record("grant",self.initial)
        with private(self.path/"grant").open("rb") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if self.guard is not None:
                require(not self.cause() and self.left()>=DM_MARGIN
                        and interval.read(self.base, "incomplete")==self.guard, "guard_changed")
                os.rename(self.base/"incomplete", self.path/"interrupted-guard")
                vault.sync_dir(self.path)
                vault.sync_dir(self.base)
            self.active=True
            why="interrupted"
            try:
                while True:
                    why=self.cause()
                    if why:
                        break
                    if self.seq+self.completed>=vault.WAKE_CHECKPOINTS:
                        why="capacity"
                        break
                    if not self.real and self.rehearsed and self.completed>=self.initial["completed"]+offline_rounds:
                        why="offline"
                        break
                    can_poll=(self.left()>=DM_MARGIN and self.used+native_model.CALLS<=self.requests
                              and (self.real or not self.rehearsed))
                    if can_poll and self.elapsed()>=self.poll_due:
                        result=self.poll()
                        emit(result)
                        # A stream of slow empty calls cannot starve a due
                        # wake. A long real conversation gives queued DMs
                        # priority at the next safe checkpoint.
                        if (self.inbox and self.real and result["submitted"] and
                                self.poll_due-self.elapsed()<.1):
                            self.poll_due=self.elapsed()
                        if result["decision"]!="no-new-message" or self.cause():
                            continue
                    if self.index+self.abandoned>=self.limit:
                        why="rounds"
                        break
                    gap=max(0,self.due-self.elapsed())
                    if self.left()<gap+self.minimum:
                        if not can_poll:
                            why="time_margin"
                            break
                        wait(min(2,max(.01,self.poll_due-self.elapsed())))
                        continue
                    if gap:
                        wait(min(2,gap,max(.01,self.poll_due-self.elapsed())) if can_poll else min(2,gap))
                        continue
                    why="failed"
                    report=wake(self.slot,False,self.real,None,False,follow=True,period=self)
                    if not report.get("ok"):
                        issue=focus.failure_receipt(report)
                        if "controller" in report:
                            issue["controller"]=native_model.failure_report(report["controller"])
                        self.record("interruption",issue)
                        break
                    item=self.finish(report)
                    emit(item)
                    if not item["complete"]:
                        why=limits.exit_for(item.get("boundary",{}).get("reason"))
                        break
            finally:
                self.active=False
                if self.dialog is not None or (self.base/"incomplete").exists():
                    why="interrupted"
                self.record("closed",dict(reason=why or "interrupted",ended=int(self.clock()),
                            reserved=self.used,completed=self.completed,received=self.received))
        return status(self.slot)


def join(slot,real,wake,emit,*,priority=False,resume=False,recover=False,check=False,window_raw=None):
    require(type(real) is bool and (not real or os.geteuid()==0),"operator_only")
    with vault.locked(slot,"gpt-6.1-terra" if real else native_model.SIMULATED) as (base,info):
        period = Connected(slot,base,info,real=real,priority=priority,resume=resume,recover=recover)
        if window_raw is not None:
            require(recover, "not_recovery")
            period.controls=limits.for_recovery(period.controls,period.until,window_raw)
        if check:
            require(recover and not period.cause() and period.left()>=DM_MARGIN and
                    period.used+native_model.CALLS<=period.requests, "period_stopped")
            return dict(verified=True,started=False,until=period.until,reserved=period.used,
                        shared_max_output=period.controls.shared_max_output,
                        shared_timeout=period.controls.shared_timeout,
                        previous=period.guard["previous"],abandoned=period.abandoned)
        return period.run_joined(wake,emit=emit)

def status(slot,*,detailed=False):
    """Validate the pre-join prefix and each committed operation against the native ledger."""
    state=focus.status(slot,detailed=True,original=True)
    base,_=vault.layout(slot)
    path=private(base/f'period-{state["previous"]:02}'/"connected",True)
    priority=(path/"priority"/"grant").is_file()
    state=_segment(base,state,path,detailed=detailed or priority,priority=False)
    if priority:
        root=private(path/"priority",True)
        tails=sorted(root.glob("resume-*"))
        require(len(tails)<=vault.WAKE_CHECKPOINTS and all(
                p.name==f"resume-{i:02}" and (p/"grant").is_file()
                for i,p in enumerate(tails,1)),"handover_order")
        for i,p in enumerate([root,*tails]):
            if i and os.path.lexists(p/"interrupted-guard"):
                state["resumptions"]=i-1
                interrupted_wake(base,state,tails[i-2],interval.read(p,"interrupted-guard"))
                state["abandoned"]=1
            elif i:
                lost=state.get("abandoned",0)
                require(state["closed"] and state["closed"]["reason"]==
                        ("operator_pause" if state["real"] else "offline")
                        and not state["issue"] and state["attempted"]==state["complete_rounds"]+lost
                        and state["totals"]["calls"]+lost==state["reserved"],"handover_prefix")
            state=_segment(base,state,private(p,True),detailed=detailed or i<len(tails),priority=True)
        state["resumptions"]=len(tails)
    return state


def _segment(base,state,path,*,detailed,priority):
    head=fields(interval.read(path,"grant"),("continued","completed","reserved","previous","until","real"))
    require(all(head[k]==state[k] for k in ("completed","previous","until","real")) and
            state["closed"] and not state["active"] and state["closed"]["ended"]<=head["continued"]<state["until"],
            "handover")
    with private(path/"grant").open("rb") as src:
        try:
            fcntl.flock(src,fcntl.LOCK_SH|fcntl.LOCK_NB)
            running=False
        except BlockingIOError:
            running=True
    dialogs=state.get("dialogs",[])
    end=state["closed"]["ended"]
    before=state["reserved"]
    checkpoint=max([state["last"]["checkpoint"]]+[d["checkpoint"] for d in dialogs])
    first=None if priority else first_reply(base,state)
    if first:
        dialogs.append(first)
        checkpoint+=1
        end=first["finished"]
        before=first["used"]
        for k in state["totals"]:
            state["totals"][k]+=first.get(k,0)
    used=before
    rows=state["rounds"]
    extra=sorted((interval.read(path,p.name) for pattern in ("reply-*","result-*")
                  for p in path.glob(pattern)),key=lambda x:x["checkpoint"])
    for item in extra:
        i=item["checkpoint"]
        require(i==checkpoint+1 and item["used"]==used+item["calls"]<=state["requests"]
                and item["calls"]>=1 and item["submitted"]==(item["calls"] if state["real"] else 0),
                "joined_ledger")
        is_dm="decision" in item
        entry=interval.read(base,f'{"dialog" if is_dm else "follow"}-{i:02}.json')
        require(entry["reserved"]==item["calls"] and entry["checkpoint"]==i
                and all(item[k]==entry[k] for k in ("in_tok","out_tok","submitted")),"joined_usage")
        if is_dm:
            start=interval.read(path,f"input-{i:02}")
            require(start["checkpoint"]==i and start["previous"]==used and
                    1<=item["calls"]<=native_model.CALLS and item["decision"]==entry["slack"]
                    and item["decision"] in slack_gate.OUTCOMES,"private_accounting")
            dialogs.append(dict(start=start["start"],queue_ms=start.get("queue_ms"),**item))
        else:
            seq=item["round"]
            focus.verify_boundary(item,entry)
            start=interval.read(path,f"begin-{seq:02}")
            window=library.validate_window(start["session"])
            require(seq==len(rows)+1==window["round"] and window["limit"]==state["limit"]
                    and window["requests_left"]==state["requests"]-used and
                    window["rest_seconds"]==state["rest_seconds"] and
                    start["start"]>=rows[-1]["finished"]+state["rest_seconds"] and
                    entry["session"]==window and entry["complete"]==item["complete"] and
                    entry["unmetered"]==item["unmetered"] and
                    all(entry["counts"][k]==v for k,v in item["activities"].items()) and
                    entry["counts"]["delivery"]==entry["counts"]["message"]==0,"joined_round")
            rows.append(dict(start=start["start"],**item))
        require(end<=start["start"]<=item["finished"] and start["start"]<head["until"],"joined_order")
        for j in range(used+1,item["used"]+1):
            event=interval.read(path,f"call-{j:03}")
            require((event.get("dialog")==i if is_dm else event.get("round")==seq) and
                    start["start"]<=event["at"]<=item["finished"] and event["at"]<head["until"],
                    "joined_reservation")
        for k in state["totals"]:
            state["totals"][k]+=item.get(k,0)
        end,used,checkpoint=item["finished"],item["used"],i
    reserved=before+len(list(path.glob("call-*")))
    require(used<=reserved<=state["requests"] and head["reserved"]==before,"joined_reservations")
    closed=interval.read(path,"closed") if (path/"closed").is_file() else None
    if closed and not running:
        require(closed["completed"]==len(rows) and closed["reserved"]==reserved and
                closed["received"]==len(dialogs),"joined_close")
    previous=state.get("private_dm",{})
    poll_count=previous.get("polls",0)+int(bool(first))
    latest=previous.get("last")
    if priority:
        if (path/"last-poll").is_file():
            latest=interval.read(path,"last-poll")
            poll_count+=number(latest.pop("count"),1,focus.SECONDS,integer=True)
    else:
        polls=[interval.read(path,p.name) for p in sorted(path.glob("poll-*"))]
        poll_count+=len(polls)
        if polls:
            latest=polls[-1]
    counts={x:sum(item["decision"]==x for item in dialogs) for x in slack_gate.OUTCOMES}
    dm=dict(**counts,received=len(dialogs),polls=poll_count,last=latest,
            interval_s=slack_gate.INTERNAL_POLL if priority else POLL,
            calls=sum(d["calls"] for d in dialogs))
    state.update(active=running,closed=closed,completed=len(rows),reserved=reserved,private_dm=dm,priority=priority,
                 sent_external=bool(dm["delivered"]),last=rows[-1],continued=head["continued"],
                 pending=(base/"incomplete").exists(),attempted=head["completed"]+len(list(path.glob("begin-*")))+state.get("abandoned",0),
                 issue=interval.read(path,"interruption") if (path/"interruption").is_file() else None)
    for k in ("complete_rounds","recorded_rounds","bad_exits","rest_gaps","rounds"):
        state.pop(k)
    state.pop("dialogs",None)
    if detailed:
        state.update(rounds=rows,dialogs=dialogs,complete_rounds=sum(r["complete"] for r in rows),
                 recorded_rounds=sum(r["outcome"]=="recorded_wakes" for r in rows),
                 bad_exits=sum(r["bad_exits"] for r in rows),
                 rest_gaps=[b["start"]-a["finished"] for a,b in zip(rows,rows[1:])])
    return state
