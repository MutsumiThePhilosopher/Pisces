"""One foreground period. Its operator ledger contains timing and counters only.

All experience still comes from the same native Monolith and its original log.
No service installation, background schedule, automatic restart or account switch.
"""
from contextlib import contextmanager
import fcntl
import os
import time

from pisces_h01 import library, native_model
from pisces_h01.codec import canonical, fields, number, require
from pisces_h01.config import private, write_private
from . import interval, night_review, vault

SECONDS=3*3600
REST=300
SUBMISSIONS=180
ROUNDS=36
# Time to create the protected workspace, complete one provider request and
# commit safely. Do not start another round for which this margin is missing.
MINIMUM=200


class Period:
    def __init__(self, slot, base, info, *, real, clock=time.time, elapsed=time.monotonic):
        self.slot,self.base,self.info=slot,base,info
        self.real=real
        self.control=base.parent/(base.name+".interval")
        self.clock,self.elapsed=clock,elapsed
        self.seq=vault.generation(base/"checkpoints",vault.WAKE_CHECKPOINTS)
        self.limit=min(ROUNDS,vault.WAKE_CHECKPOINTS-self.seq)
        require(self.limit>0,"capacity")
        self.used=self.index=0
        self.completed=0
        self.started=int(clock())
        self.until=self.started+SECONDS
        self.deadline=elapsed()+SECONDS
        self.due=elapsed()
        self.active=False
        self.closed=night_review.closed_marker(self.control)
        self.path=base/f"period-{self.seq:02}"

    def left(self):
        return min(self.until-self.clock(),self.deadline-self.elapsed())

    def cause(self):
        if not self.closed.is_file() or (self.control/"stop").exists():
            return "operator_stop"
        if (self.control/"pause").exists():
            return "operator_pause"
        if self.used>=SUBMISSIONS:
            return "requests"
        if self.left()<=0:
            return "deadline"
        return ""

    def record(self,name,obj):
        write_private(self.path/name,canonical(obj).encode())
        vault.sync_dir(self.path)

    @contextmanager
    def writer(self,slot,pin):
        # The caller holds the original slot lock continuously, including during rest.
        require(self.active and slot==self.slot and pin==self.info["profile"],"changed_slot")
        yield self.base,self.info

    def begin(self,seq):
        require(self.active and not self.cause() and self.elapsed()>=self.due
                and self.left()>=MINIMUM-30 and self.index<self.limit
                and seq==self.seq+self.index and self.completed==self.index,"round_inactive")
        self.index+=1
        self.prior=self.used
        window=library.validate_window(dict(round=self.index,limit=self.limit,rest_seconds=REST,
                   seconds_left=int(self.left())-30,requests_left=SUBMISSIONS-self.used))
        self.record(f"begin-{self.index:02}",dict(start=int(self.clock()),session=window))
        return window

    def reserve(self):
        require(self.active and self.index==self.completed+1 and not self.cause() and self.left()>=140,
                "period_stopped")
        # Reserve before the outer provider is entered. Never remove a reservation.
        self.used+=1
        self.record(f"call-{self.used:03}",dict(round=self.index,at=int(self.clock())))
        require(self.left()>=135 and self.closed.is_file() and
                not any((self.control/k).exists() for k in ("stop","pause")), "period_stopped")

    def finish(self,report):
        require(report.get("ok") and report.get("verified") and
                report["checkpoint"]==self.seq+self.index and
                report["provider_turns"]==(self.used-self.prior if self.real else 0),"period_commit")
        r=report["result"]
        require(r["calls"]==self.used-self.prior and r["stopped"] and r["paused"] and
                r["ledger_matches"] and r["replay_matches"] and not r["sent_external"],"period_ledger")
        self.completed+=1
        record=dict(round=self.index,checkpoint=report["checkpoint"],finished=int(self.clock()),
                    calls=r["calls"],used=self.used,submitted=report["provider_turns"],
                    retries=report["client_retries"],unmetered=len(r["interrupted"]),
                    complete=r["complete"],outcome=report["outcome"],rest=report["requested_rest"],
                    web=len(report.get("public_status",[])),
                    web_ok=report.get("public_status",[]).count("ok"),
                    activities={k:r["counts"][k] for k in ("thought","observation","action","idle",
                                "shell-output","final","h01.request","message","delivery")},
                    bad_exits=sum(v!=0 for v in r["shell_exits"]), **r["usage"])
        self.record(f"result-{self.index:02}",record)
        # Completion is measured after native FINAL, replay and durable checkpointing.
        self.due=self.elapsed()+REST
        return record

    def run(self,wake, *, wait=time.sleep, emit=lambda stats:None, offline_rounds=1):
        number(offline_rounds,1,ROUNDS,integer=True)
        require(not self.active and not self.path.exists() and not self.cause(),"inactive")
        for item in self.base.glob("period-*"):
            require((private(item,True)/"closed").is_file(),"inspect_prior_period")
        self.path.mkdir(mode=0o700)
        vault.sync_dir(self.base)
        self.record("grant",dict(start=self.started,until=self.until,real=self.real,limit=self.limit,
                     previous=self.seq,requests=SUBMISSIONS,rest_seconds=REST))
        with private(self.path/"grant").open("rb") as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.active=True
            why="interrupted"
            try:
                while True:
                    why=self.cause()
                    if why:
                        break
                    if self.index>=self.limit:
                        why="rounds"
                        break
                    gap=max(0,self.due-self.elapsed())
                    if self.left()<gap+MINIMUM:
                        why="time_margin"
                        break
                    if gap:
                        wait(min(2,gap))
                        continue
                    why="failed"
                    report=wake(self.slot,False,self.real,None,False,follow=True,period=self)
                    if not report.get("ok"):
                        failure=report.get("failure")
                        safe=("trial_failed","controller_exit","controller_status","trial_timeout",
                              "provider_network","provider_output","provider_auth","period_stopped",
                              "remaining_budget","inspection_failed","checkpoint_not_saved",
                              "follow_reconciliation","KeyboardInterrupt","TimeoutExpired")
                        issue=dict(category=failure if failure in safe else "unclassified",
                                   submitted=report.get("provider_turns",0))
                        if "controller" in report:
                            issue["controller"]=native_model.failure_report(report["controller"])
                        self.record("interruption",issue)
                        break
                    item=self.finish(report)
                    emit(item)
                    if not item["complete"]:
                        why="incomplete"
                        break
                    if not self.real and self.completed>=offline_rounds:
                        # The offline operator command defaults to one complete rehearsal.
                        why="offline"
                        break
            finally:
                self.active=False
                self.record("closed",dict(reason=why or "interrupted",ended=int(self.clock()),
                            completed=self.completed,reserved=self.used))
        return status(self.slot)


def status(slot):
    base,_=vault.layout(slot)
    dirs=sorted(base.glob("period-*"))
    if not dirs:
        return dict(active=False,started=False,sent_external=False)
    path=private(dirs[-1],True)
    header=fields(interval.read(path,"grant"),("start","until","real","limit","previous","requests","rest_seconds"))
    require(path.name==f'period-{header["previous"]:02}' and header["until"]-header["start"]==SECONDS
            and header["requests"]==SUBMISSIONS and header["rest_seconds"]==REST
            and type(header["real"]) is bool,"period_grant")
    number(header["limit"],1,ROUNDS,integer=True)
    with private(path/"grant").open("rb") as fd:
        try:
            fcntl.flock(fd,fcntl.LOCK_SH | fcntl.LOCK_NB)
            running=False
        except BlockingIOError:
            running=True
    result=[]
    for i in range(1,header["limit"]+1):
        if not (path/f"result-{i:02}").is_file():
            break
        item=interval.read(path,f"result-{i:02}")
        began=interval.read(path,f"begin-{i:02}")
        window=library.validate_window(began["session"])
        used=result[-1]["used"] if result else 0
        require(item["round"]==window["round"]==i and item["checkpoint"]==header["previous"]+i
                and item["calls"]==item["used"]-used>0 and item["used"]<=SUBMISSIONS
                and window["requests_left"]==SUBMISSIONS-used and window["limit"]==header["limit"]
                and item["submitted"]==(item["calls"] if header["real"] else 0)
                and item["activities"]["message"]==item["activities"]["delivery"]==0
                and began["start"]>= (result[-1]["finished"]+REST if result else header["start"])
                and began["start"]<=item["finished"] and began["start"]<header["until"],"period_order")
        for j in range(used+1,item["used"]+1):
            event=interval.read(path,f"call-{j:03}")
            require(event["round"]==i and began["start"]<=event["at"]<=item["finished"] and
                    event["at"]<header["until"],"period_time")
        follow=interval.read(base,f'follow-{item["checkpoint"]:02}.json')
        require(follow["session"]==window and follow["reserved"]==item["calls"] and
                all(follow[k]==item[k] for k in ("in_tok","out_tok","complete","submitted","unmetered"))
                and all(follow["counts"][k]==v for k,v in item["activities"].items()),"period_history")
        result.append(dict(start=began["start"],**item))
    reserved=len(list(path.glob("call-*")))
    require((result[-1]["used"] if result else 0)<=reserved<=SUBMISSIONS,"period_reservations")
    closed=interval.read(path,"closed") if (path/"closed").is_file() else None
    if closed and not running:
        require(closed["completed"]==len(result) and closed["reserved"]==reserved,"closed_counts")
    issue=interval.read(path,"interruption") if (path/"interruption").is_file() else None
    return dict(**header,active=running,closed=closed,completed=len(result),reserved=reserved,issue=issue,
                attempted=len(list(path.glob("begin-*"))),sent_external=False,
                pending=(base/"incomplete").exists(),last=result[-1] if result else None,
                totals={k:sum(x[k] for x in result) for k in
                        ("calls","submitted","unmetered","in_tok","out_tok","web","web_ok","retries")})


def launch(slot,live,wake,emit):
    require(type(live) is bool and (not live or not os.geteuid()),"operator_only")
    with vault.locked(slot,"gpt-6.1-terra" if live else native_model.SIMULATED) as (base,info):
        before=vault.generation(base/"checkpoints",vault.WAKE_CHECKPOINTS)
        night_review.authorize_dialog(slot,live,before)
        return Period(slot,base,info,real=live).run(wake,emit=emit)
