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
                 resume=False, recover=False, fresh=False, projection=False, presentation=False,
                 continuity=None):
        require(type(priority) is bool and type(resume) is bool and (priority or not resume),"resume_mode")
        require(type(recover) is bool and (not recover or resume), "recover_mode")
        require(type(projection) is bool and (not projection or resume and not recover and not fresh),
                "projection_mode")
        require(type(presentation) is bool and (not presentation or
                resume and not projection and not recover and not fresh), "presentation_mode")
        self.rejected_prompt=None
        self.rejected_prompts=0
        self.unsealed=None
        super().__init__(slot,base,info,real=real,clock=clock,elapsed=elapsed,
                         continuity=continuity is not None)
        self.continuity=continuity
        if continuity is not None:
            from .managed_period import Window
            require(type(continuity) is Window and not any((priority,resume,recover,fresh,
                    projection,presentation)), "exclusive_period")
            continuity.configure(self)
            return
        if fresh:
            require(fresh is True and priority and not resume and not recover and
                    not self.cause() and not (base/"incomplete").exists(),"new_period")
            for item in base.glob("period-*"):
                require((private(item,True)/"closed").is_file(),"inspect_prior_period")
            old=focus.status(slot)
            if old.get("start"):
                require(old["closed"] and not old["active"] and not old["pending"] and not old["issue"]
                        and old["real"] is real and old["closed"]["ended"]<=clock(),
                        "inspect_prior_period")
                if real and old.get("last"):
                    self.due=elapsed()+max(0,old["last"]["finished"]+self.rest+1-clock())
            if real:
                from .compat_history import last_seal
                self.due=max(self.due,elapsed()+last_seal(base)+self.rest-clock())
            self.guard=self.dialog=None
            self.abandoned=self.used=self.received=self.rehearsed=self.polls=0
            self.inbox=slack_gate.Inbox()
            self.poll_due=elapsed()
            self.initial=dict(start=self.started,until=self.until,real=real,previous=self.seq,priority=True,
                              requests=self.requests,rest_seconds=self.rest,limit=self.limit)
            return
        old=focus.status(slot,detailed=True,original=not priority)
        require(old.get("closed") and old["real"] is real and not old["active"], "closed_required")
        self.guard = None
        self.abandoned = old.get("abandoned",0)
        self.rejected_prompts=old.get("rejected_prompts",0)
        if not recover and not projection and not presentation:
            require(not old["pending"] and not old["issue"] and old["completed"]>0 and
                    old["completed"]+int(bool(self.abandoned))+self.rejected_prompts==old["attempted"] and
                    old["completed"]==old["complete_rounds"] and
                    old["totals"]["calls"]+self.abandoned==old["reserved"]
                    and old["closed"]["reason"]==("operator_pause" if real else "offline"),
                    "clean_pause_required")
        self.path=self.base/f'period-{old["previous"]:02}'/"connected"
        self.inbox=slack_gate.Inbox() if priority else None
        if priority:
            require("private_dm" in old and old.get("priority") is resume and
                    old["private_dm"]["received"]==len(old["dialogs"])+old["private_dm"].get("inline",0),
                    "joined_only")
            self.path=self.path/"priority"
            if old.get("direct"):
                require(resume and not recover,"direct_period")
                self.path=base/f'period-{old["previous"]:02}'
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
                if projection:
                    from . import projection_stop
                    require(nxt==1 and old.get("direct") and old["pending"],"projection_guard")
                    self.guard=interval.read(base,"incomplete")
                    self.unsealed=projection_stop.inspect(slot,base,self.path,old,self.guard)
                    self.abandoned=self.unsealed["reserved"]
                if presentation:
                    from . import presentation_stop
                    require(old.get("direct") and old["pending"] and not self.rejected_prompts,
                            "presentation_guard")
                    self.guard=interval.read(base,"incomplete")
                    prior=self.path if nxt==1 else self.path/f"resume-{nxt-1:02}"
                    self.rejected_prompt=presentation_stop.inspect(slot,base,prior,old,self.guard)
                    self.rejected_prompts=1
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
        last=old["closed"]["ended"] if projection or presentation else old["last"]["finished"]
        require(last<=old["closed"]["ended"]<=clock()<self.until and
                (not first or first["finished"]<=clock()) and
                self.until-self.started<=self.controls.shared_seconds and self.limit<=self.controls.shared_rounds
                and self.requests<=self.controls.shared_requests and self.rest>=self.controls.rest_seconds,
                "outside_period")
        self.deadline=elapsed()+(self.until-clock())
        self.due=elapsed()+max(0,last+self.rest+1-clock())
        if recover:
            self.due=max(self.due,elapsed()+old["closed"]["ended"]+self.rest+1-clock())
        self.poll_due=elapsed()
        self.initial=dict(continued=int(clock()),completed=self.completed,reserved=self.used,
                          previous=old["previous"],until=self.until,real=real)
        self.dialog=None
        self.received=prior_dm+old.get("private_dm",{}).get("inline",0)
        self.rehearsed=int(bool(first))
        self.polls=0

    def apply_window(self, until, raw):
        # Use the mode selected by the owner. The request cannot change
        # the policy source or the rest inherited from an older period.
        self.controls = limits.for_recovery(self.controls, until, raw,
                                            simulated=self.real is False)

    def allowed(self,seq):
        # A last permitted request is allowed to finish, never to start another request.
        require(self.active and self.cause() in ("","requests") and self.left()>10 and
                self.index==self.completed and seq==self.seq+self.completed
                and seq<self.capacity,"period_stopped")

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
        self.polled(started,status,self.used-prior,delay)
        return dict(poll=self.polls,decision=status,submitted=self.used-prior if self.real else 0,
                    reserved=self.used)

    def polled(self,started,status,calls,delay):
        receipt=dict(start=started,finished=int(self.clock()),decision=status,calls=calls)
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

    def run_joined(self,wake,*,emit,wait=time.sleep,offline_rounds=0):
        number(offline_rounds,0,2,integer=True)
        if self.continuity is not None:
            require(not offline_rounds and not self.active, "exclusive_period")
            return self.continuity.run(self,wake,emit)
        require(not self.active and not self.cause() and not os.path.lexists(self.path)
                and self.left()>=DM_MARGIN and self.used+native_model.CALLS<=self.requests,
                "cannot_join_period")
        night_review.authorize_dialog(self.slot,self.real,self.seq+self.completed,pending=self.guard)
        if self.real:
            with slack_pair.Store().locked() as store:
                if self.unsealed or self.rejected_prompt:
                    from . import projection_stop
                    projection_stop.no_exchange(store,self.started)
                store.verify()
        self.path.mkdir(mode=0o700)
        vault.sync_dir(self.path.parent)
        self.record("grant",self.initial)
        with private(self.path/"grant").open("rb") as handle:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if self.guard is not None:
                require(not self.cause() and self.left()>=DM_MARGIN
                        and interval.read(self.base, "incomplete")==self.guard, "guard_changed")
                name="interrupted-guard"
                if self.unsealed:
                    self.record("discarded",self.unsealed)
                    name="unsealed-guard"
                if self.rejected_prompt:
                    self.record("rejected-prompt",self.rejected_prompt)
                    name="presentation-guard"
                require(not os.path.lexists(self.path/name),"existing_guard")
                os.rename(self.base/"incomplete", self.path/name)
                vault.sync_dir(self.path)
                vault.sync_dir(self.base)
            self.active=True
            why="interrupted"
            try:
                while True:
                    why=self.cause()
                    if why:
                        break
                    if self.seq+self.completed>=self.capacity:
                        why="capacity"
                        break
                    if not self.real and self.rehearsed and self.completed>=self.initial.get("completed",0)+offline_rounds:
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
                    if self.index+int(bool(self.abandoned))+self.rejected_prompts>=self.limit:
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
        return focus.status(self.slot)


def join(slot,real,wake,emit,*,priority=False,resume=False,recover=False,check=False,window_raw=None):
    require(type(real) is bool and (not real or os.geteuid()==0),"operator_only")
    with vault.locked(slot,"gpt-6.1-terra" if real else native_model.SIMULATED) as (base,info):
        period = Connected(slot,base,info,real=real,priority=priority,resume=resume,recover=recover)
        if window_raw is not None:
            require(recover, "not_recovery")
            period.apply_window(period.until, window_raw)
        if check:
            require(recover and not period.cause() and period.left()>=DM_MARGIN and
                    period.used+native_model.CALLS<=period.requests, "period_stopped")
            return dict(verified=True,started=False,until=period.until,reserved=period.used,
                        shared_max_output=period.controls.shared_max_output,
                        shared_timeout=period.controls.shared_timeout,
                        previous=period.guard["previous"],abandoned=period.abandoned)
        return period.run_joined(wake,emit=emit)

def continue_projection(slot,real,wake,emit,raw,*,check=False):
    """Manual, scope-specific continuation, keeping the original wall-clock cutoff."""
    from pisces_h01.codec import parse
    require(type(real) is bool and real is (not os.geteuid()),"operator_only")
    policy=fields(parse(raw,512),("previous","until","reserved","shared_timeout","shared_max_output"))
    with vault.locked(slot,"gpt-6.1-terra" if real else native_model.SIMULATED) as (base,info):
        p=Connected(slot,base,info,real=real,priority=True,resume=True,projection=True)
        require(number(policy.pop("previous"),1,47,integer=True)==p.seq and
                number(policy.pop("reserved"),1,180,integer=True)==p.used==p.abandoned,
                "different_loss")
        p.apply_window(p.until, focus.canonical(policy).encode())
        issue=interval.read(p.path.parent,"interruption")
        require(p.controls.shared_max_output<=issue["max_output"] and
                p.controls.autonomous_effort==issue["requested_effort"] and not p.cause()
                and p.left()>=DM_MARGIN and p.requests-p.used>=native_model.CALLS,
                "period_stopped")
        if check:
            return dict(verified=True,started=False,until=p.until,previous=p.seq,reserved=p.used,
                        remaining=p.requests-p.used,shared_timeout=p.controls.shared_timeout,
                        shared_max_output=p.controls.shared_max_output,rest_seconds=p.rest)
        return p.run_joined(wake,emit=emit,offline_rounds=1)


def continue_presentation(slot, real, wake, emit, raw, *, check=False):
    """Manually resume after an operator review of a first-input byte mismatch."""
    from pisces_h01.codec import parse
    require(type(real) is bool and real is (not os.geteuid()), "operator_only")
    policy=fields(parse(raw,512),("previous","until","reserved","shared_timeout","shared_max_output"))
    with vault.locked(slot,"gpt-6.1-terra" if real else native_model.SIMULATED) as (base,info):
        p=Connected(slot,base,info,real=real,priority=True,resume=True,presentation=True)
        seq=p.seq+p.completed
        require(number(policy.pop("previous"),1,47,integer=True)==seq and
                number(policy.pop("reserved"),1,180,integer=True)==p.used,
                "different_prefix")
        p.apply_window(p.until, focus.canonical(policy).encode())
        state=focus.status(slot,detailed=True)
        prior=state["last"]["boundary"]
        require(not p.cause() and p.left()>=DM_MARGIN and p.requests-p.used>=native_model.CALLS
                and prior["effort"]==p.controls.autonomous_effort
                and prior["max_output"]>=p.controls.shared_max_output
                and prior["worker_seconds"]>=p.controls.shared_timeout
                and not os.path.lexists(p.path), "period_stopped")
        if check:
            return dict(verified=True,started=False,until=p.until,previous=seq,reserved=p.used,
                        remaining=p.requests-p.used,shared_timeout=p.controls.shared_timeout,
                        shared_max_output=p.controls.shared_max_output,rest_seconds=p.rest,
                        submitted=0,abandoned=p.abandoned)
        return p.run_joined(wake,emit=emit,offline_rounds=1)


def start(slot,real,wake,emit,*,check=False,window_raw=None):
    """One new, explicit, priority grant. Never restart or extend an old one."""
    require(type(real) is bool and (not real or not os.geteuid()),"operator_required")
    with vault.locked(slot,"gpt-6.1-terra" if real else native_model.SIMULATED) as (base,info):
        p=Connected(slot,base,info,real=real,priority=True,fresh=True)
        if window_raw is not None:
            from pisces_h01.codec import parse
            policy=fields(parse(window_raw,512),("previous","until","shared_max_output","shared_timeout"))
            require(number(policy.pop("previous"),1,p.capacity,integer=True)==p.seq,
                    "wrong_checkpoint")
            end=number(policy["until"],p.started+DM_MARGIN,p.until,integer=True)
            p.apply_window(end, focus.canonical(policy).encode())
            p.until=p.initial["until"]=end
            p.deadline=min(p.deadline,p.elapsed()+end-p.clock())
        require(not os.path.lexists(p.path) and p.left()>=DM_MARGIN and
                p.requests>=native_model.CALLS,"period_capacity")
        if check:
            night_review.authorize_dialog(slot,real,p.seq)
            return dict(verified=True,started=False,previous=p.seq,until=p.until,requests=p.requests,
                        shared_timeout=p.controls.shared_timeout,shared_max_output=p.controls.shared_max_output,
                        ordinary_effort=p.controls.ordinary_effort,autonomous_effort=p.controls.autonomous_effort,
                        slack_checked=False)
        return p.run_joined(wake,emit=emit,offline_rounds=1)


def status(slot,*,detailed=False,direct=None):
    """Validate the pre-join prefix and each committed operation against the native ledger."""
    base,_=vault.layout(slot)
    if direct is not None:
        path=private(direct,True)
        root=path
        priority=True
        state=None
    else:
        state=focus.status(slot,detailed=True,original=True)
        path=private(base/f'period-{state["previous"]:02}'/"connected",True)
        priority=(path/"priority"/"grant").is_file()
        state=_segment(base,state,path,detailed=detailed or priority,priority=False)
        root=path/"priority"
    if priority:
        root=private(root,True)
        tails=sorted(root.glob("resume-*"))
        require(len(tails)<=vault.WAKE_CHECKPOINTS and all(
                p.name==f"resume-{i:02}" and (p/"grant").is_file()
                for i,p in enumerate(tails,1)),"handover_order")
        for i,p in enumerate([root,*tails]):
            if i and (os.path.lexists(p/"presentation-guard") or os.path.lexists(p/"rejected-prompt")):
                from . import presentation_stop
                require(direct is not None and i==1+int(bool(state.get("abandoned"))) and
                        not any(os.path.lexists(p/name) for name in
                                ("unsealed-guard","discarded","interrupted-guard")), "invalid_presentation")
                meta=presentation_stop.proof(root if i==1 else tails[i-2],state,
                                             interval.read(p,"presentation-guard"))
                require(interval.read(p,"rejected-prompt")==meta,"changed_rejection")
                state["rejected_prompts"]=1
                state["discarded_end"]=meta["ended"]
            elif i and (os.path.lexists(p/"unsealed-guard") or os.path.lexists(p/"discarded")):
                from . import projection_stop
                require(i==1 and direct is not None and not os.path.lexists(p/"interrupted-guard"),
                        "invalid_discard")
                meta=projection_stop.proof(root,state,interval.read(p,"unsealed-guard"))
                require(interval.read(p,"discarded")==meta,"changed_discard")
                state["abandoned"]=meta["reserved"]
                state["discarded_end"]=meta["ended"]
            elif i and os.path.lexists(p/"interrupted-guard"):
                require(i>1 and direct is None,"unexpected_guard")
                state["resumptions"]=i-1
                interrupted_wake(base,state,tails[i-2],interval.read(p,"interrupted-guard"))
                state["abandoned"]=1
            elif i:
                lost=state.get("abandoned",0)
                require(state["closed"] and state["closed"]["reason"]==
                        ("operator_pause" if state["real"] else "offline")
                        and not state["issue"] and state["attempted"]==state["complete_rounds"]+
                        int(bool(lost))+state.get("rejected_prompts",0)
                        and state["totals"]["calls"]+lost==state["reserved"],"handover_prefix")
            state=_segment(base,state,private(p,True),detailed=detailed or i<len(tails),priority=True)
        state["resumptions"]=len(tails)
    return state


def _segment(base,state,path,*,detailed,priority):
    fresh=state is None
    if fresh:
        config=fields(interval.read(path,"grant"),("start","until","real","limit","previous","requests",
                                                   "rest_seconds","priority"))
        require(priority and config["priority"] is True and type(config["real"]) is bool and
                path.name==f'period-{config["previous"]:02}' and
                200<=config["until"]-config["start"]<=focus.SECONDS,"priority_grant")
        number(config["previous"],1,vault.classic_limit(base)-1,integer=True)
        number(config["requests"],1,focus.SUBMISSIONS,integer=True)
        limits.round_rest(config["rest_seconds"])
        number(config["limit"],1,focus.ROUNDS,integer=True)
        head=dict(continued=config["start"],completed=0,reserved=0,until=config["until"])
        state=dict(**config,direct=True,rounds=[],reserved=0,totals=dict.fromkeys(
                   ("calls","submitted","unmetered","in_tok","out_tok","web","web_ok","retries"),0))
    else:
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
    end=state["start"] if fresh else state["closed"]["ended"]
    before=state["reserved"]
    checkpoint=max([state["previous"]+len(state["rounds"])+len(dialogs)]+[d["checkpoint"] for d in dialogs])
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
            embedded=entry.get("inline",[])
            posted=0
            if "inline" in entry:
                from .inline import validate
                require(priority,"not_priority")
                posted=validate(embedded,state["real"],item["calls"])
            require(item.get("inline")==entry.get("inline") and
                    (not state.get("discarded_end") or start["start"]>=
                     state["discarded_end"]+state["rest_seconds"]) and
                    seq==len(rows)+1==window["round"] and window["limit"]==state["limit"]
                    and window["requests_left"]==state["requests"]-used and
                    window["rest_seconds"]==state["rest_seconds"] and
                    (not rows or start["start"]>=rows[-1]["finished"]+state["rest_seconds"]) and
                    entry["session"]==window and entry["complete"]==item["complete"] and
                    entry["unmetered"]==item["unmetered"] and
                    all(entry["counts"][k]==v for k,v in item["activities"].items()) and
                    entry["counts"]["delivery"]==posted and
                    entry["counts"]["message"]==len(embedded)+posted,"joined_round")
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
    embedded=[e for item in rows for e in item.get("inline",[])]
    if closed and not running:
        require(closed["completed"]==len(rows) and closed["reserved"]==reserved and
                closed["received"]==len(dialogs)+len(embedded),"joined_close")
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
    combined=dialogs+embedded
    counts={x:sum(item["decision"]==x for item in combined) for x in (*slack_gate.OUTCOMES,"reply-failed")}
    dm=dict(**counts,received=len(combined),polls=poll_count,last=latest,
            inline=len(embedded),presented=sum(e["presented"] for e in embedded),
            interval_s=slack_gate.INTERNAL_POLL if priority else POLL,
            calls=sum(d["calls"] for d in combined))
    state.update(active=running,closed=closed,completed=len(rows),reserved=reserved,private_dm=dm,priority=priority,
                 sent_external=bool(dm["delivered"]),last=rows[-1] if rows else None,continued=head["continued"],
                 pending=(base/"incomplete").exists(),attempted=head["completed"]+len(list(path.glob("begin-*")))+
                 int(bool(state.get("abandoned")))+state.get("rejected_prompts",0),
                 issue=interval.read(path,"interruption") if (path/"interruption").is_file() else None)
    for k in ("complete_rounds","recorded_rounds","bad_exits","rest_gaps","rounds"):
        state.pop(k,None)
    state.pop("dialogs",None)
    if detailed:
        state.update(rounds=rows,dialogs=dialogs,complete_rounds=sum(r["complete"] for r in rows),
                 recorded_rounds=sum(r["outcome"]=="recorded_wakes" for r in rows),
                 bad_exits=sum(r["bad_exits"] for r in rows),
                 rest_gaps=[b["start"]-a["finished"] for a,b in zip(rows,rows[1:])])
    return state
