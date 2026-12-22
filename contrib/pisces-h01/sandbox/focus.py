"""One foreground period. Its operator ledger contains timing and counters only.

All experience still comes from the same native Monolith and its original log.
No service installation, background schedule, automatic restart or account switch.
"""
from contextlib import contextmanager
import fcntl
import os
import time

from pisces_h01 import library, native_model, limits
from pisces_h01.codec import canonical, fields, number, require
from pisces_h01.config import private, write_private
from . import interval, night_review, vault

SECONDS=3*3600
SUBMISSIONS=180
ROUNDS=36
# Time to create the protected workspace, complete one provider request and
# commit safely. Do not start another round for which this margin is missing.
MINIMUM=200


def failure_receipt(report):
    """Keep refusals distinct from voluntary pauses without copying exceptions or content."""
    from pisces_h01.diagnostic import usage
    allowed = {"trial_failed","controller_exit","controller_status","trial_timeout",
               "period_stopped","remaining_budget","inspection_failed","checkpoint_not_saved",
               "follow_reconciliation","KeyboardInterrupt","TimeoutExpired","client_refused",
               "unmatched_context","usage_mismatch","classification","effort","output_ceiling"}
    allowed.update("provider_"+c for c in ("network","worker_timeout","idle_timeout","window_deadline",
                   "output","auth","access","quota","model","schema",
                   "configuration","provider","protocol","client_io","unexpected_capability",
                   "unexpected_item","no_eligible_model","output_limit","unmetered","reply_rejected"))
    failure = report.get("failure")
    issue = dict(category=failure if failure in allowed else "unclassified",
                 submitted=number(report.get("provider_turns",0),0,SUBMISSIONS,integer=True))
    if report.get("requests"):
        last=report["requests"][-1]
        if "measured" in last:
            issue["refused_usage"]=usage(last["measured"])
        if last.get("requested_effort") in limits.EFFORTS:
            issue["requested_effort"]=last["requested_effort"]
        if "max_output" in last:
            issue["max_output"]=number(last["max_output"],1,limits.SHARED_OUTPUT,integer=True)
    return issue


class Period:
    def __init__(self, slot, base, info, *, real, clock=time.time, elapsed=time.monotonic,
                 continuity=False):
        self.slot,self.base,self.info=slot,base,info
        self.real=real
        self.control=base.parent/(base.name+".interval")
        self.clock,self.elapsed=clock,elapsed
        capacity=vault.classic_limit(base)
        if continuity:
            from . import archive_policy
            capacity=archive_policy.limit(base,info)
        self.capacity=capacity
        self.seq=vault.generation(base/"checkpoints",capacity)
        self.controls = (limits.operator(simulated=True)
                         if not real and not continuity else limits.operator())
        self.requests = self.controls.shared_requests
        self.rest = self.controls.rest_seconds
        self.limit=min(self.controls.shared_rounds,capacity-self.seq)
        require(self.limit>0,"capacity")
        self.used=self.index=0
        self.completed=0
        self.started=int(clock())
        self.until=self.started+self.controls.shared_seconds
        self.deadline=elapsed()+self.controls.shared_seconds
        self._expired=False
        self.span_remaining=None
        self.due=elapsed()
        self.active=False
        self.closed=night_review.closed_marker(self.control)
        self.path=base/f"period-{self.seq:02}"

    @property
    def minimum(self):
        return max(MINIMUM,limits.admission(self.controls.shared_timeout)+50)

    def between(self):
        require(self.active and self.index==self.completed+1,"not_in_wake")
        cause=self.cause()
        if cause in ("operator_stop","operator_pause"):
            return cause
        if cause or self.left()<limits.admission(self.controls.shared_timeout)+30:
            return "window_margin"
        return None

    def left(self):
        left=min(self.until-self.clock(),self.deadline-self.elapsed())
        if self.span_remaining is not None:
            left=min(left,self.span_remaining())
        if left<=0:
            self._expired=True
        return min(0,left) if self._expired else left

    def cause(self):
        if getattr(self,"span_control",None) and (self.span_control/"halt").exists():
            return "operator_stop"
        if not self.closed.is_file() or (self.control/"stop").exists():
            return "operator_stop"
        if (self.control/"pause").exists():
            return "operator_pause"
        if self.used>=self.requests:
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
                and self.left()>=self.minimum-30 and self.index<self.limit
                and seq==self.seq+self.index and self.completed==self.index,"round_inactive")
        self.index+=1
        self.prior=self.used
        window=library.validate_window(dict(round=self.index,limit=self.limit,rest_seconds=self.rest,
                   seconds_left=int(self.left())-30,requests_left=self.requests-self.used))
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
        embedded=r.get("inline",[])
        if "inline" in r:
            from .inline import validate
            require(getattr(self,"inbox",None) is not None,"priority_only")
            validate(embedded,self.real,r["calls"])
        require(r["calls"]==self.used-self.prior and r["stopped"] and r["paused"] and
                r["ledger_matches"] and r["replay_matches"] and
                r["sent_external"] is any(e["decision"]=="delivered" for e in embedded),"period_ledger")
        self.completed+=1
        record=dict(round=self.index,checkpoint=report["checkpoint"],finished=int(self.clock()),
                    boundary=night_review.boundary(report),
                    calls=r["calls"],used=self.used,submitted=report["provider_turns"],
                    retries=report["client_retries"],unmetered=len(r["interrupted"]),
                    complete=r["complete"],outcome=report["outcome"],rest=report["requested_rest"],
                    web=len(report.get("public_status",[])),
                    web_ok=report.get("public_status",[]).count("ok"),
                    activities={k:r["counts"][k] for k in ("thought","observation","action","idle",
                                "shell-output","final","h01.request","message","delivery")},
                    bad_exits=sum(v!=0 for v in r["shell_exits"]), **r["usage"])
        if embedded:
            record["inline"]=embedded
            self.received+=len(embedded)
        self.record(f"result-{self.index:02}",record)
        # Completion is measured after native FINAL, replay and durable checkpointing.
        self.due=self.elapsed()+self.rest
        return record

    def run(self,wake, *, wait=time.sleep, emit=lambda stats:None, offline_rounds=1):
        number(offline_rounds,1,ROUNDS,integer=True)
        require(not self.active and not self.path.exists() and not self.cause(),"inactive")
        for item in self.base.glob("period-*"):
            require((private(item,True)/"closed").is_file(),"inspect_prior_period")
        self.path.mkdir(mode=0o700)
        vault.sync_dir(self.base)
        self.record("grant",dict(start=self.started,until=self.until,real=self.real,limit=self.limit,
                     previous=self.seq,requests=self.requests,rest_seconds=self.rest))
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
                    if self.left()<gap+self.minimum:
                        why="time_margin"
                        break
                    if gap:
                        wait(min(2,gap))
                        continue
                    why="failed"
                    report=wake(self.slot,False,self.real,None,False,follow=True,period=self)
                    if not report.get("ok"):
                        issue=failure_receipt(report)
                        if "controller" in report:
                            issue["controller"]=native_model.failure_report(report["controller"])
                        self.record("interruption",issue)
                        break
                    item=self.finish(report)
                    emit(item)
                    if not item["complete"]:
                        why=limits.exit_for(item.get("boundary",{}).get("reason"))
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


def status(slot,*,detailed=False,original=False):
    base,_=vault.layout(slot)
    dirs=sorted(base.glob("period-*"))
    if not dirs:
        return dict(active=False,started=False,sent_external=False)
    path=private(dirs[-1],True)
    if interval.read(path,"grant").get("priority") is True:
        from .connected import status as connected_status
        require(not original,"already_priority")
        return connected_status(slot,detailed=detailed,direct=path)
    if not original and (path/"connected"/"grant").is_file():
        from .connected import status as connected_status
        return connected_status(slot,detailed=detailed)
    header=fields(interval.read(path,"grant"),("start","until","real","limit","previous","requests","rest_seconds"))
    limits.round_rest(header["rest_seconds"])
    require(path.name==f'period-{header["previous"]:02}' and 200<=header["until"]-header["start"]<=SECONDS
            and number(header["requests"],1,SUBMISSIONS,integer=True)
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
        item=fields(interval.read(path,f"result-{i:02}"),
                    ("round","checkpoint","finished","calls","used","submitted","retries","unmetered",
                     "complete","outcome","rest","web","web_ok","activities","bad_exits","in_tok","out_tok"),
                    ("boundary",))
        began=fields(interval.read(path,f"begin-{i:02}"),("start","session"))
        fields(item["activities"],("thought","observation","action","idle","shell-output","final",
                                  "h01.request","message","delivery"))
        require(item["outcome"] in night_review.WAKE_CHOICES and type(item["complete"]) is bool and
                type(item["rest"]) is bool and 0<=item["web_ok"]<=item["web"]<=4,"period_activity")
        for field in ("retries","unmetered","in_tok","out_tok","bad_exits","web","web_ok"):
            number(item[field],0,10**9,integer=True)
        for count in item["activities"].values():
            number(count,0,10**6,integer=True)
        window=library.validate_window(began["session"])
        used=result[-1]["used"] if result else 0
        require(item["round"]==window["round"]==i and item["checkpoint"]==header["previous"]+i
                and item["calls"]==item["used"]-used>0 and item["used"]<=header["requests"]
                and window["requests_left"]==header["requests"]-used and window["limit"]==header["limit"]
                and window["rest_seconds"]==header["rest_seconds"]
                and item["submitted"]==(item["calls"] if header["real"] else 0)
                and item["activities"]["message"]==item["activities"]["delivery"]==0
                and began["start"]>= (result[-1]["finished"]+header["rest_seconds"] if result else header["start"])
                and began["start"]<=item["finished"] and began["start"]<header["until"],"period_order")
        for j in range(used+1,item["used"]+1):
            event=interval.read(path,f"call-{j:03}")
            require(event["round"]==i and began["start"]<=event["at"]<=item["finished"] and
                    event["at"]<header["until"],"period_time")
        follow=interval.read(base,f'follow-{item["checkpoint"]:02}.json')
        verify_boundary(item,follow)
        require(follow["session"]==window and follow["reserved"]==item["calls"] and
                all(follow[k]==item[k] for k in ("in_tok","out_tok","complete","submitted","unmetered"))
                and all(follow["counts"][k]==v for k,v in item["activities"].items()),"period_history")
        result.append(dict(start=began["start"],**item))
    reserved=len(list(path.glob("call-*")))
    require((result[-1]["used"] if result else 0)<=reserved<=header["requests"],"period_reservations")
    closed=interval.read(path,"closed") if (path/"closed").is_file() else None
    if closed and not running:
        require(closed["completed"]==len(result) and closed["reserved"]==reserved,"closed_counts")
    issue=interval.read(path,"interruption") if (path/"interruption").is_file() else None
    state=dict(**header,active=running,closed=closed,completed=len(result),reserved=reserved,issue=issue,
                attempted=len(list(path.glob("begin-*"))),sent_external=False,
                pending=(base/"incomplete").exists(),last=result[-1] if result else None,
                totals={k:sum(x[k] for x in result) for k in
                        ("calls","submitted","unmetered","in_tok","out_tok","web","web_ok","retries")})
    if detailed:
        state["rounds"]=result
        state["complete_rounds"]=sum(x["complete"] for x in result)
        state["recorded_rounds"]=sum(x["outcome"]=="recorded_wakes" for x in result)
        state["bad_exits"]=sum(x["bad_exits"] for x in result)
        state["rest_gaps"]=[y["start"]-x["finished"] for x,y in zip(result,result[1:])]
    return state


def verify_boundary(item,follow):
    require(item.get("boundary")==follow.get("boundary"),"boundary_match")
    if "boundary" in item:
        night_review.check_boundary(item["boundary"],item["complete"],item["unmetered"])


def brief(state):
    """Current period totals, without importing the historical one-wake grant."""
    from datetime import datetime,timedelta,timezone
    def display(t):
        return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).strftime("%m-%d %H:%M:%S")
    if "start" not in state:
        return "没有连续运行时段。"
    if state["active"]:
        label="本轮执行中" if state["pending"] else ("轮间休息中" if state["rest_seconds"] else "等待下一轮")
    elif state["closed"]:
        label="已结束"
    else:
        label="运行器已退出，待核对"
    counts=state["totals"]
    rows=state["rounds"]
    outputs=[f'当前时段{label}。北京时间 {display(state["start"])} 开始，最晚 {display(state["until"])} 停止。',
             f'启动 {state["attempted"]} 轮，已封存 {len(rows)} 轮，完整 {state["complete_rounds"]} 轮，'
             f'其中有活动记录 {state["recorded_rounds"]} 轮。',
             f'共享额度已预留 {state["reserved"]}/{state["requests"]} 次。已封存的真实提交 {counts["submitted"]} 次，'
             f'缺少原生用量记录 {counts["unmetered"]} 次。',
             f'原生账本输入 {counts["in_tok"]} tokens，输出 {counts["out_tok"]} tokens。金额未知。',
             f'公开读取成功 {counts["web_ok"]}/{counts["web"]} 次。命令非零退出 {state["bad_exits"]} 次。',
             '其他时段和当前未封存的数据另计。']
    if state.get("abandoned"):
        outputs.append(f'中断时已预留但未封存的调用 {state["abandoned"]} 次，仍计入上限。')
    if "private_dm" in state:
        dm=state["private_dm"]
        outputs.append(f'本时段已核对 {dm["received"]} 条本人私信，Slack 确认 {dm["delivered"]} 条回复，'
                       f'明确不回复 {dm["no-reply"]} 次，未确认 {dm["unconfirmed"]} 次，'
                       f'失败 {dm["failed"]} 次，跳过 {dm["skipped"]} 次。')
        outputs.append(f'查收 {dm["polls"]} 次。时段内空闲时约每 {dm.get("interval_s",60)} 秒检查一次，'
                       '正在执行的任务会延长间隔。')
        if dm.get("inline"):
            outputs.append(f'其中 {dm["inline"]} 条在自主思考中途接入，'
                           f'{dm["presented"]} 条已进入同一轮的下一次模型请求，'
                           f'回复器生成失败 {dm["reply-failed"]} 次。')
        if state["active"] and (state["until"]-time.time()<320 or state["requests"]-state["reserved"]<6):
            outputs.append("时间或请求额度不足以再开始完整私聊。")
    else:
        outputs.append('此时段关闭消息收发。')
    if state["rest_gaps"]:
        outputs.append(f'已完成的轮间休息最短 {min(state["rest_gaps"])} 秒。')
    if rows:
        outputs.append(f'上轮自主思考在 {display(rows[-1]["finished"])} 封存，调用模型 {rows[-1]["calls"]} 次。')
        if "boundary" in rows[-1]:
            info=rows[-1]["boundary"]
            outputs.append(f'结束原因 {info["reason"]}。最后一次请求档位 {info["effort"]}，'
                           f'接收上限 {info["max_output"]}，用时 {info["elapsed_ms"]} 毫秒。')
            if "window_ms" in info:
                outputs.append(f'连续无进展上限 {info["worker_seconds"]} 秒。'
                               f'提交时距模型硬截止 {info["window_ms"]} 毫秒。')
            if "progress_events" in info:
                outputs.append(f'收到有效进展 {info["progress_events"]} 次，'
                               f'结束时距上次进展或计时开始 {info["quiet_ms"]} 毫秒。')
            if "refused_usage" in info:
                u=info["refused_usage"]
                outputs.append(f'另有未执行的返回，输入 {u.get("in_tok","未知")}，'
                               f'输出 {u.get("out_tok","未知")}，其中推理 {u.get("think_tok","未知")}。')
    if state["issue"] or state["pending"] and not state["active"]:
        outputs.append('检测到中断。请先核对检查点与预算记录。')
    return "\n".join(outputs)


def launch(slot,live,wake,emit):
    require(type(live) is bool and (not live or not os.geteuid()),"operator_only")
    with vault.locked(slot,"gpt-6.1-terra" if live else native_model.SIMULATED) as (base,info):
        before=vault.generation(base/"checkpoints",vault.classic_limit(base))
        night_review.authorize_dialog(slot,live,before)
        return Period(slot,base,info,real=live).run(wake,emit=emit)
