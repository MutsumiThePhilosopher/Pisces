"""One foreground grant through the existing sealed native session runner."""
from __future__ import annotations

from contextlib import nullcontext
import os
import runpy
import time
import uuid

from pisces_h01 import native_model
from pisces_h01.codec import Fault, canonical, one, require
from pisces_h01.config import write_private
from . import night_review, slack_gate, slack_pair, vault
from .native import BASE


class Rehearsal(slack_gate.Exchange):
    """The transport boundary of an explicitly offline session. Never loads a token."""
    def __init__(self,instance,permitted):
        super().__init__(None,instance,permitted,real=False)

    def check(self):
        self.permitted()
        require(self.elapsed()-self.start<270,"slack_deadline")

    def begin(self,kind,*,period_start=None,inbox=None,before_claim=None):
        self.check()
        if before_claim:
            before_claim()
        require(not self.claimed,"one_exchange")
        self.claimed=True
        self.grant=slack_gate.ticket(dict(instance=str(uuid.uuid4()),kind=kind,real=False,
                          address=slack_gate.address(bytes.fromhex(self.instance),"offline")),False)
        body="Please acknowledge this synthetic direct message " + self.grant["instance"][:8] + "."
        return self.grant,(body if kind=="reply" else None)

    def submit(self,data):
        require(self.claimed and not self.used,"already_reserved")
        self.used=True
        self.check()
        self.receipt=slack_gate.envelope(data,self.grant)
        self.result="simulated"
        return self.result


def operate(slot, kind, *, live, period=None):
    one(kind,("note","reply"))
    require(type(live) is bool and (not live or os.geteuid()==0),"operator_only")
    trial=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
    probe=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
    report={}
    require(period is None or (kind=="reply" and period.real is live),"private_reply_only")
    pin="gpt-6.1-terra" if live else native_model.SIMULATED
    with (vault.locked(slot,None if live else pin) if period is None else period.writer(slot,pin)) as (p,info):
        require((info["profile"]!=native_model.SIMULATED) is live,"provider_mismatch")
        seq=vault.generation(p/"checkpoints",vault.WAKE_CHECKPOINTS)
        require(0<seq<vault.WAKE_CHECKPOINTS,"capacity")
        guard=p/"incomplete"
        folder=p.parent/(p.name+".interval")
        def permitted():
            require(not any(os.path.lexists(folder/k) for k in ("pause","stop"))
                    and night_review.closed_marker(folder).is_file(),"operator_stop")
            if period is not None:
                period.allowed(seq)
        permitted()
        require(not os.path.lexists(guard),"inspect_interruption")
        inbox=getattr(period,"inbox",None)
        metrics=auth=None
        def preflight():
            nonlocal metrics,auth
            metrics=night_review.authorize_dialog(slot,live,seq)
            if kind=="note":
                require(metrics["slack_received"]>0,"first_private_message_required")
            auth=trial["authorized"](probe) if live else None
            require(not live or auth["pin"]==info["profile"],"provider_mismatch")
            if inbox is not None:
                require(period.left()>native_model.SECONDS+15,"period_stopped")
        if inbox is None:
            preflight()
        lock=slack_pair.Store().locked() if live else nullcontext()
        with lock as store:
            exchange=(slack_gate.Exchange(store,info["instance"],permitted,real=True) if live else
                      Rehearsal(info["instance"],permitted))
            pending=exchange.begin(kind,period_start=period.started if period is not None else None,
                                   inbox=inbox,before_claim=preflight if inbox is not None else None)
            if pending is None:
                return dict(ok=True,decision="no-new-message",submitted=0,sent_external=False)
            _,body=pending
            require(metrics is not None,"reply_preflight")
            exchange.check()
            if period is not None:
                period.begin_dialog(seq,wait_ms=getattr(exchange,"wait_ms",None))
            def before():
                exchange.check()
                if period is not None:
                    period.reserve_dialog(seq)
            write_private(guard,canonical(dict(previous=seq,attempted=int(time.time()))).encode())
            vault.sync_dir(p)
            if kind=="reply":
                try:
                    trial["launch"](auth,probe,report,local=(slot,False,body),dialog=seq+1,
                                    before_turn=before,exchange=exchange)
                except Fault as exc:
                    if not live and report.get("controller") and hasattr(exc,"add_note"):
                        exc.add_note(canonical(native_model.failure_report(report["controller"])))
                    raise
            else:
                trial["launch"](auth,probe,report,wake=(slot,seq+1,None,[]),
                                before_turn=exchange.check,exchange=exchange)
            require(vault.generation(p/"checkpoints",vault.WAKE_CHECKPOINTS)==seq+1,"checkpoint_not_saved")
            result=report["result"]
            status=exchange.expect(result)
            if kind=="reply":
                night_review.commit_dialog(p,seq+1,live,report)
            else:
                night_review.commit_follow(p,seq+1,live,report)
            guard.unlink()
            vault.sync_dir(p)
            verified=night_review.review(slot,True)
            require(verified["verified"] and
                    verified["reconciled"]["slack_exchanges"]==metrics["slack_exchanges"]+1,
                    "slack_reconciliation")
            if period is not None:
                period.finish_dialog(seq,report)
            return dict(ok=status not in ("failed","unconfirmed","skipped") and result.get("complete",True),
                        kind=kind,checkpoint=seq+1,decision=status,verified=True,
                        submitted=report["provider_turns"],calls=result["calls"],usage=result["usage"],
                        sent_external=result["sent_external"],simulated=not live)
