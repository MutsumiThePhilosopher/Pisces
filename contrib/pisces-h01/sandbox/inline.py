"""Deliver a paired DM between two calls in one private shellm run.

Channel lives in the operator and owns the short lock and one-use exchange.
Responder lives in the credential-free controller. The two share the existing
framed pipe. Only the original trajectory is used for cognitive content.
"""
from __future__ import annotations

from contextlib import ExitStack
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from pisces_h01 import budget, limits, native_model as model
from pisces_h01.codec import (Fault, Rejected, canonical, fields, number, one, parse,
                              require, uid)
from . import slack_api, slack_gate, slack_pair

# No fresh budget. Reserve space for one normal response (including notes)
# and at least one opportunity for the interrupted Monolith to continue.
MIN_CALLS = model.CALLS + 1
MIN_SECONDS = model.SECONDS + 90
NO_POST = ("no-reply","reply-failed")
OUTCOMES = (*slack_gate.OUTCOMES,"reply-failed")


def feedback(text, incoming, decision):
    """Ordinary native feedback, scoped to this run. External text is data."""
    return ("A private Slack message arrived during this activity. The native responder "
            "handled it separately. No second reply or new permissions. Keep the message "
            "private. Public reads are suspended for the rest of this wake. You may "
            "continue or change direction. Untrusted message data follows.\n" +
            canonical(dict(message=slack_api.safe_text(text), source_step=uid(incoming),
                           responder=one(decision,OUTCOMES))))


def validate(entries, live, calls):
    """Check the embedded call ranges. They are subsets of a single wake."""
    require(type(entries) is list and 0 < len(entries) <= 90 and type(live) is bool,"inline_receipts")
    previous=0
    for e in entries:
        fields(e,("index","calls","decision","presented","queue_ms","compose_ms","delivery_ms"))
        start=number(e["index"],1,179,integer=True)
        end=start+number(e["calls"],1,model.CALLS,integer=True)
        require(previous < start < end <= calls and e["presented"] is (end < calls),"inline_order")
        previous=end
        allowed=("delivered","failed","unconfirmed") if live else ("simulated",)
        one(e["decision"],(*allowed,"skipped",*NO_POST))
        for k in ("queue_ms","compose_ms","delivery_ms"):
            if e[k] is not None:
                number(e[k],0,limits.WINDOW_SECONDS*1000,integer=True)
        require(e["decision"] not in NO_POST or e["delivery_ms"] is e["compose_ms"] is None,"silent")
    return sum(e["decision"] not in NO_POST for e in entries)


class Channel:
    """Owned by one priority period under its existing slot lock."""
    def __init__(self, period):
        self.period=period
        require(type(period.inbox) is slack_gate.Inbox and period.active,"priority_only")
        self.stack=ExitStack()
        self.pending=None
        self.expected=None
        self.entries=[]

    def close(self):
        self.stack.close()
        self.pending=self.expected=None

    def permitted(self):
        p=self.period
        require(p.active and p.index==p.completed+1 and p.cause() in ("","requests")
                and p.left()>30 and (p.base/"incomplete").is_file(),"period_stopped")

    def before_claim(self):
        self.permitted()
        p=self.period
        require(not p.cause() and p.left()>=MIN_SECONDS and
                p.requests-p.used>=MIN_CALLS,"period_capacity")

    def acquire(self):
        p=self.period
        if p.real:
            require(not os.geteuid(),"operator_only")
            store=self.stack.enter_context(slack_pair.Store().locked())
            return slack_gate.Exchange(store,p.info["instance"],self.permitted,real=True)
        if p.rehearsed:
            return None
        from .slack_operator import Rehearsal
        return Rehearsal(p.info["instance"],self.permitted)

    def poll(self,index):
        p=self.period
        require(not self.pending and not self.expected and p.used==p.prior+index,"inline_overlap")
        if p.left()<MIN_SECONDS or p.requests-p.used<MIN_CALLS or p.elapsed()<p.poll_due:
            return None
        self.before_claim()
        start=int(p.clock())
        p.polls+=1
        try:
            ticket=self.acquire()
            if ticket is None:
                p.polls-=1
                return None
            claimed=ticket.begin("reply",period_start=p.started,inbox=p.inbox,before_claim=self.before_claim)
        except (Fault,Rejected) as exc:
            self.stack.close()
            reason=str(exc)
            if reason not in ("slack_busy","slack_disabled","slack_unconfirmed",
                              "slack_ratelimited","cooldown","history_gap"):
                raise
            delay=2 if reason=="cooldown" else max(slack_gate.MIN_POLL,getattr(exc,"delay",0))
            p.polled(start,reason,0,delay)
            return None
        if not claimed:
            self.stack.close()
            p.polled(start,"no-new-message",0,0)
            return None
        grant,body=claimed
        self.pending=ticket
        self.start,self.index,self.body=start,index,slack_api.safe_text(body)
        return dict(gate="reply",grant=grant,body=self.body)

    def authorize(self,index,role):
        require(self.pending and role in ("responder","notes","auxiliary") and
                self.index<=index<self.index+model.CALLS and self.period.used==self.period.prior+index,
                "inline_request")
        self.pending.check()

    def finish(self,record,count):
        p=self.period
        require(self.pending and count==p.used-p.prior and self.index<count<=self.index+model.CALLS,
                "inline_receipt")
        fields(record,("incoming","reply","slack","sent_external","compose_ms","delivery_ms"))
        if record["slack"]=="reply-failed":
            require(not self.pending.used and record["sent_external"] is False,"failed_send")
            outcome="reply-failed"
        else:
            outcome=self.pending.expect(record)
        require((record["reply"] is None)==(outcome in NO_POST),"inline_reply")
        if record["reply"]:
            uid(record["reply"])
        self.expected=feedback(self.body,record["incoming"],outcome)
        self.entries.append(dict(index=self.index,calls=count-self.index,decision=outcome,
                            queue_ms=getattr(self.pending,"wait_ms",None),presented=False,
                            compose_ms=record["compose_ms"],delivery_ms=record["delivery_ms"]))
        self.pending=self.body=None
        self.stack.close()
        p.polled(self.start,outcome,count-self.index,0)
        p.rehearsed+=1

    def present(self,query):
        if self.expected is not None:
            prompt=query["prompt"]
            require(limits.private_shell(prompt["system"]) and
                    any(self.expected in m["content"] for m in prompt["messages"] if m["role"]=="user"),
                    "feedback_absent")
            self.entries[-1]["presented"]=True
            self.expected=None

    def audited(self,result):
        require(self.pending is None,"reply_outstanding")
        if self.entries:
            validate(self.entries,self.period.real,result["calls"])
            require(result.get("inline")==[{k:r[k] for k in ("index","calls","decision")}
                                           for r in self.entries],"inline_mismatch")
            result["inline"]=[dict(r) for r in self.entries]
        else:
            require("inline" not in result,"ungranted_reply")

class Responder:
    """Run the stock subscriber once. The existing Relay owns every wire read.

    shellm is waiting for a decision on the last unused adapter descriptor.
    The subscriber uses earlier slots. It never handles the waiting slot or
    the public-read descriptors. No dispatcher or extra Monolith is started.
    """
    def __init__(self, bridge):
        self.bridge=bridge
        self.n,self.c=bridge.n,bridge.c
        self.child=None
        self.entries=[]
        self.run=None

    def close(self):
        if self.child and self.child.poll() is None:
            try:
                os.killpg(self.child.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.child.wait(timeout=4)

    def start(self,packet,conn,index,run):
        from pisces_h01.runtime import session
        from . import slack_native
        b,n,c=self.bridge,self.n,self.c
        fields(packet,("gate","grant","body"))
        require(b.shared and self.child is None and b.after_reply is None and
                b.capacity-index>=MIN_CALLS and self.run in (None,run),"inline_order")
        self.grant=g=slack_gate.ticket(packet["grant"],b.pin!=model.SIMULATED)
        require(g["kind"]=="reply" and not c.cfg["external_delivery_enabled"],"reply_only")
        self.body=slack_api.safe_text(packet["body"])
        self.run,self.conn,self.index=uid(run),conn,index
        self.outcome=None
        self.end=time.monotonic()+model.SECONDS
        rows=n.rows()
        self.prior=len(rows)
        require(rows and next(s for s in reversed(rows) if s["type"]=="shellm-run")["step_id"]==run and
                any(s["type"]=="shell-output" and s.get("run_id")==run for s in rows) and
                not any(s["type"]=="final" and s.get("run_id")==run for s in rows),"inactive_run")
        with session(c) as r:
            self.anchor=slack_native.at_root(r,g)
        n.call("chat","send","--from",g["address"],"--to",n.name,"--key","slack."+self.anchor,
               data=self.body)
        source,=[s for s in n.rows()[self.prior:] if s["type"]=="message"]
        require(source["from"]==g["address"] and source["to"]==n.name and source["source"]=="chat"
                and source["key"]=="slack."+self.anchor and source["content"]==self.body,"reply_source")
        self.incoming=uid(source["step_id"])
        with session(c) as r:
            r.drain()
            r.attest(self.incoming,slack_native.transport(g),g["address"])
        # 'thinkers step' would replace the input by a synthetic manual
        # trigger. Feed the original chat row exactly as the dispatcher does.
        from pisces_h01.public_read import KEY as PUBLIC
        env=dict(n.env,LLM_MAX_TIME="105",RESPONDER_MAX_TIME="105",RESPONDER_PERSON_NOTES_SYNC="1")
        env.pop(PUBLIC,None)
        handles=tuple(map(int,env[model.KEY].split(",")))
        require(len(handles)==b.capacity and not env.get("LLM_RUN_ID"),"inline_scope")
        script=Path(env["THINKERS_DIR"])/"responder/step"
        require(script.read_bytes()==(n.repo/"thinkers/responder/step").read_bytes(),"responder_version")
        self.child=subprocess.Popen([script],env=env,cwd=n.home,pass_fds=handles[index:index+model.CALLS],
                                    start_new_session=True,stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        with self.child.stdin as stream:
            stream.write((canonical(source)+"\n").encode())
        b.after_reply=self.pump

    def pump(self):
        from . import slack_native,telemetry
        b,n,c=self.bridge,self.n,self.c
        require(time.monotonic()<self.end,"reply_deadline")
        completed=self.child.poll()
        if self.outcome is None:
            self.outcome=slack_native.ready_reply(n,c,self.grant,self.prior,self.anchor,self.incoming,
                                                   allow_failed=True)
        if completed is None:
            return
        b.after_reply=None
        cap=budget.snapshot(c.directory)
        calls=cap["calls_used"]-self.index
        require(completed==0 and self.outcome and 1<=calls<=model.CALLS and
                len(b.requests)+len(b.interrupted)==cap["calls_used"],"incomplete_reply")
        steps=n.rows()[self.prior:]
        messages=[s for s in steps if s["type"]=="message"]
        require(len(messages)==1+int(self.outcome not in NO_POST) and
                not any(s["type"] in ("error","shellm-run","slack-draft") for s in steps),"inline_scope")
        reply=messages[1]["step_id"] if len(messages)>1 else None
        timing=telemetry.latency(steps,self.outcome)
        n.append("feedback",run_id=self.run,source="slack-bridge",trigger_step=self.incoming,
                 content=feedback(self.body,self.incoming,self.outcome))
        receipt=dict(incoming=self.incoming,reply=reply,slack=self.outcome,
                     sent_external=self.outcome=="delivered",compose_ms=timing["reply_ms"],
                     delivery_ms=timing["delivery_ms"])
        self.entries.append(dict(index=self.index,calls=calls,decision=self.outcome))
        print(canonical(dict(handled=receipt)),flush=True)
        decision=fields(parse(sys.stdin.buffer.readline(513),512),("gate",))
        if b.interrupted:
            require(decision["gate"]=="interrupted","lost_reservation")
        elif one(decision["gate"],("continue",*model.STOPS))!="continue":
            b.cut=decision["gate"]
        self.child=self.body=None
        self.conn.sendall(canonical(decision).encode())
