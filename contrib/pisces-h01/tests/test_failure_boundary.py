"""End only the current segment when the provider accounts for an unusable reply."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call, chat, profile
from support import Clock
from pisces_h01.codec import millis
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers import compat
from pisces_h01.continuity.providers.deepseek import DeepSeek
from monitor.readout import refusal_label
from sandbox.period_channel import Authority
from pisces_h01.continuity.native import terminal_refusal
import test_managed_direct as base
from test_managed_native import bash
from test_native_history import settings
from test_window_ladder import synthetic


class Recovery(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def exercise(self,deep,first=None,reason=None,tag=None):
        clock=Clock()
        clock.t=millis()
        offset=time.monotonic()-clock.t/1000
        mono=lambda:offset+clock.t/1000
        j=Journal(self.control,clock=clock,monotonic=mono)
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        proof={}
        later=bash("printf recovered > resumed\nFINAL='A fresh wake.'")
        words="My reply after the failed step."
        captures=[]
        opts=settings(8)
        if not deep:
            for k in ("flash_paid_micro","terra_spent","policy_version","extra"):
                opts.pop(k)
        async def scenario(j,t,g,p):
            rpc=[words,"The visitor asked a question.",later]
            if deep:
                link=HTTP([first,chat(later)])
                g.providers["deepseek"]=DeepSeek(g.grant.backends["deepseek"],link)
            else:
                rpc.insert(0," ")
            g.providers["codex"]=compat.Ephemeral(g.grant,dict(namespace=synthetic(
                Path(folder.name),rpc,captures)),None)
            sent=[]
            async with Host(g,self.native) as h:
                async def wait(seconds):
                    if not sent:
                        self.assertEqual(owner.ended,1)
                        unit,=[v.data for v in j.items("unit").values()]
                        rec=unit["receipt"]
                        state="rejected" if reason else "completed"
                        self.assertEqual((unit["state"],unit["accounting"],rec["reason"]),
                                         (state,"known",reason))
                        service=j.get("service",unit["segment"]).data
                        self.assertEqual(service["reason"],"proposal_rejected")
                        self.assertFalse(service["errors"])
                        self.assertEqual(service["code"],0 if reason else 78)
                        self.assertEqual(refusal_label(rec,unit["receive"]),tag)
                        self.assertEqual(terminal_refusal(unit),bool(reason))
                        if reason:
                            for bad in (dict(presented=None),dict(role="responder"),dict(cancel_at=1),
                                        dict(accounting="unknown"),dict(held=1,amount=2)):
                                self.assertFalse(terminal_refusal(dict(unit,**bad)))
                            for bad in (dict(result_hash="0"*64),dict(usage=None),dict(usage={}),
                                        dict(remote_end=False),dict(retries=1),dict(harness_end=False),
                                        dict(reason="transport"),dict(activity_hash=None)):
                                self.assertFalse(terminal_refusal(dict(unit,receipt=dict(rec,**bad))))
                                self.assertIsNone(refusal_label(dict(rec,**bad),unit["receive"]))
                        proof.update(terminal=state,reason=reason,operator_label=tag,
                                     service=service["reason"],code=service["code"],
                                     earlier_actions=len(j.items("action")),retries=rec["retries"])
                        self.assertFalse(g.ledger.pending())
                        self.assertFalse(j.items("action"))
                        if deep and reason:
                            self.flash(g,unit)
                        ident=self.post("Is this session receiving messages?")
                        sent.append(ident)
                        await base.until(lambda:j.get("reply",ident) and
                                         j.get("reply",ident).data["state"]=="simulated",45)
                        await base.until(lambda:not h.launches)
                        self.assertGreater(owner.status()["rest_ms"],0)
                    clock.advance(max(1,round(seconds*1000)))
                    await asyncio.sleep(0)
                owner=Cognition(h,direct=Paired(h,self.store,self.start),wait=wait)
                result=await owner.run()
                states=[v.data["state"] for v in j.items("unit").values()]
                self.assertEqual((result["phase"],result["failures"],result["ended"]),
                                  ("rounds",[],2), (states, result["phase"],result["failures"]))
                self.assertEqual(sorted(states),["completed"]*3+["rejected" if reason else "completed"])
                self.assertEqual((self.count(),len(sent),len(j.items("action"))),(1,1,1))
                self.assertFalse(any(k=="chat.postMessage" for k,_ in self.web.calls))
                self.assertEqual(len(captures)+(len(link.calls) if deep else 0),4)
                proof.update(phase=result["phase"],failures=result["failures"],returned=result["ended"],
                             replies=self.count(),calls=len(states),actions=len(j.items("action")))
                self.assertFalse((self.native.work/"forbidden").exists())
                self.assertEqual((self.native.work/"resumed").read_text(),"recovered")
        self.drive(scenario,rounds=2,rest_ms=300_000,clock=dict(now=clock,monotonic=mono),
                   journal=j,duration=660000,**opts)
        self.assertEqual(replay(self.control).checksum(),j.checksum())
        if os.getenv("H01_EVIDENCE"):
            dest=Path(os.environ["H01_EVIDENCE"])/("local-"+(tag or "unparsed")+".json")
            dest.write_text(json.dumps(dict(proof,replay=True,synthetic=True),sort_keys=True)+"\n")

    def flash(self,g,unit):
        # Use the actual outer owner's price calculation. It may not lift a
        # reservation on a merely local refusal or an unverified terminal.
        r=unit["receipt"]
        b=g.grant.backends["deepseek"]
        before=g.grant.flash_paid_micro
        hold=b.price(b.max_input,unit["receive"])
        def settle(proof):
            owner=SimpleNamespace(grant=g.grant,draining=False,hold=before+hold)
            Authority.settle_flash(owner,SimpleNamespace(e=unit),proof)
            return owner.draining,owner.hold
        self.assertEqual(settle(r),(False,before+unit["amount"]))
        for changes in (dict(remote_end=False),dict(harness_end=False),dict(usage=None),
                        dict(activity_hash=None),dict(calls=2),dict(retries=1),
                        dict(reason="transport"),dict(state="unknown"),
                        dict(protocol={}),dict(usage=dict(r["usage"],cached=0))):
            self.assertEqual(settle(dict(r,**changes)),(True,before+hold))

    def test_empty_terra_result_does_not_lose_mail_or_the_next_wake(self):
        self.exercise(False,reason="reply_rejected",tag="unusable_response")

    def test_metered_deepseek_without_a_visible_answer(self):
        self.exercise(True,chat(),reason="empty_response",tag="empty_response")

    def test_metered_provider_refusal_with_uncommitted_tool_data(self):
        tool=call("sandbox_job","touch forbidden")
        self.exercise(True,chat(tools=[tool],finish="content_filter"),reason="incomplete_content_filter",
                      tag="provider_filter")

    def test_metered_resource_stop_does_not_retry(self):
        self.exercise(True,chat("uncommitted",finish="insufficient_system_resource"),
                      reason="incomplete_insufficient_system_resource",tag="provider_resource")

    def test_unfenced_word_is_not_a_script_and_does_not_take_down_slack(self):
        self.exercise(True,chat("FINAL"))

    def test_no_execution_or_second_correction_after_rejected_tool_then_empty_result(self):
        async def run(j,t,g,p):
            bad=call("invalid_tool","touch forbidden")
            good=bash("printf authorized > resumed\nFINAL='New wake.'")
            link=HTTP([chat(tools=[bad]),chat(),chat(good)])
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as h:
                blocked=await h.step(t)
                self.assertEqual((blocked.finish,blocked.code,blocked.errors),("proposal_rejected",0,[]))
                self.assertEqual(len(link.calls),2)
                self.assertFalse(g.ledger.pending())
                self.assertFalse(j.items("action"))
                self.assertFalse((self.native.work/"forbidden").exists())
                again=await h.step(t)
                self.assertEqual((again.finish,again.code),("local_final",0))
                self.assertEqual(len(link.calls),3)
                self.assertEqual((self.native.work/"resumed").read_text(),"authorized")
        self.drive(run,profile=profile())
