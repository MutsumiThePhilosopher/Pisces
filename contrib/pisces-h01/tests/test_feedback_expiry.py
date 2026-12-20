"""The private protocol cache is disposable. These exercise the actual two-process owner."""
import asyncio
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from deep_fixture import chat, call
from pisces_h01.codec import Rejected,canonical
from pisces_h01.continuity.providers import deepseek
from sandbox import managed_period as owner, period_flash, sealed
from test_period_mail import private_log
from test_dual_vault import run,old_checkout


class Expiry(unittest.TestCase):
    def test_expiry_between_tool_and_feedback(self):
        self.exercise("feedback")

    def test_expiry_after_dispatch_before_completed_response(self):
        self.exercise("stream")

    def test_recover_only_proved_interruption_without_retry(self):
        self.exercise("legacy")

    def exercise(self,point):
        setup=period_flash.Service.__init__
        deliver=period_flash.feedback
        base_store=owner.offline_store
        calls=[]
        observed=[]
        effects=[]
        failures=[]
        transient="temporary-protocol-value"
        def quiet(p,stack):
            store=base_store(p,stack)
            rpc=store.rpc
            def invoke(token,method,payload):
                result,scope=rpc(token,method,payload)
                if method=="conversations.history":
                    result["messages"]=[]
                return result,scope
            store.rpc=invoke
            return store
        def init(service,a):
            setup(service,a)
            self.assertFalse(service.external)
            def respond(body):
                calls.append(json.loads(body))
                service.fixture.called+=1
                if len(calls)==1:
                    return chat(tools=[call("sandbox_job","printf '+ ' >> trace && printf north")],
                                opaque=transient)
                if len(calls)==2:
                    return chat(tools=[call("sandbox_job","printf east && cat trace")],opaque=transient)
                return chat("```bash\nFINAL='We reached the eastern bank.'\n```")
            service.fixture.respond=respond
        def expire(a,row):
            engine=a.providers["deepseek"]
            sid=row["session"]
            current=engine.transcripts.get(sid)
            if len(calls)==2 and point!="stream":
                current.expiry=0
                engine.drop(sid,current.sequence,"expired")
                if point=="legacy":
                    failures.append("feedback_expired")
                    raise Rejected("feedback_expired")
                self.assertIsNone(engine.checkpoint(sid))
                self.assertFalse(current.messages)
                for bad in (dict(row,request=row["grant"]),
                            dict(row,rows=[dict(row["rows"][0],tool_call_id="other")])):
                    with self.assertRaises(Rejected):
                        deliver(a,bad)
            deliver(a,row)
            effects.append(json.loads(row["rows"][0]["content"])["stdout"])
            if len(calls)==2:
                observed.append(engine.checkpoint(sid))
                with self.assertRaises(Rejected):
                    deliver(a,row)
        stop=sealed.stop
        def teardown(proc,*args,**kw):
            if point=="legacy" and failures and proc.poll() is None:
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    pass
            return stop(proc,*args,**kw)
        serve=owner.Authority.serve
        async def disconnect(authority):
            # Reproduce a closed channel while the worker can still finish its
            # shutdown. No synthesized journal entry, receipt or funding.
            try:
                return await serve(authority)
            except Rejected:
                if point=="legacy":
                    await authority.port.close()
                    failures.append("channel_closed")
                raise
        transport=period_flash.Service.exchange
        async def stream(self_,request,body,profile,opts,fence,sent,feed):
            receipt=await transport(self_,request,body,profile,opts,fence,sent,feed)
            if len(calls)==2 and point=="stream":
                current,=self_.a.providers["deepseek"].transcripts.values()
                current.expiry=0
            return receipt
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            slot=folder/"slot"
            old=old_checkout(folder)/"deploy/pisces-night"
            boot=subprocess.run([old,"--offline",slot,"--once"],env=sealed.BASE_ENV,
                    input=b"A river on the map.",capture_output=True,timeout=175)
            self.assertEqual(boot.returncode,0)
            first=prior=private_log(slot,1)
            def invoke(op):
                return run([BASE/"deploy/pisces-continuity","--"+op,slot],None,sealed.BASE_ENV)
            invoke("extend-archive")
            invoke("extend-image")
            if point=="legacy":
                self.assertTrue(invoke("offline-owl")["ok"])
                initial=private_log(slot,2)
                self.assertTrue(initial.startswith(prior))
                prior=initial
            with patch.object(sealed,"stop",teardown),patch.object(owner.Authority,"serve",disconnect),patch.object(owner,"offline_store",quiet),patch.object(period_flash.Service,"__init__",init), \
                    patch.object(period_flash.Service,"exchange",stream),patch.object(period_flash,"feedback",expire):
                if point=="legacy":
                    with self.assertRaisesRegex(Rejected,"^(feedback_expired|worker_exit)$"):
                        owner.entry("offline-owl",str(slot))
                    self.assertEqual(failures,["feedback_expired","channel_closed"])
                else:
                    owner.entry("offline-owl",str(slot))
            path,=(p for p in slot.glob("v2-*") if owner.read(p/"grant")["previous"]==(2 if point=="legacy" else 1))
            if point=="legacy":
                self.assertEqual(len(calls),2)
                self.assertFalse((path/"drained").exists())
                original=next((path/"stage/ids/pisces/trajectories").glob("*/trajectory.jsonl"))
                before=original.read_bytes()
                self.assertTrue(before.startswith(prior))
                evidence=path/"receipt-002"
                evidence.rename(path/"hold")
                with self.assertRaises(Rejected):
                    owner.entry("verify-closed",str(slot))
                (path/"hold").rename(evidence)
                checked=owner.entry("verify-closed",str(slot))
                self.assertEqual(checked["new_calls"],0)
                self.assertTrue(checked["interrupted_feedback"])
                self.assertFalse((slot/"checkpoints/v3").exists())
                saved=owner.entry("seal-closed",str(slot))
                self.assertTrue(saved["interrupted"] and saved["replay_matches"])
                self.assertFalse(saved["ok"] or saved["automatic_resume"])
                self.assertEqual(original.read_bytes(),before)
                self.assertTrue(private_log(slot,3).startswith(before))
                self.assertEqual(len(list(path.glob("reservation-*"))),2)
                with self.assertRaises(Rejected):
                    owner.entry("seal-closed",str(slot))
            else:
                self.assertEqual(effects,["north","east+ "])
                self.assertEqual(observed,[None])
                self.assertEqual(len(calls),3)
                self.assertNotIn(transient,canonical(calls[2]))
                self.assertIn("east",canonical(calls[2]))
                self.assertEqual(owner.read(path/"receipt-003")["protocol"]["rollover"],"expired")
                self.assertEqual(owner.read(path/"actions-002")["actions"],[["sandbox_job",0]])
                self.assertEqual(invoke("status")["completed"],1)
            gen=3 if point=="legacy" else 2
            self.assertEqual((slot/f"checkpoints/v{gen}/ids/pisces/workdir/trace").read_text(),"+ ")
            self.assertTrue(invoke("preflight")["ready"])
            self.assertEqual(first,private_log(slot,1))
            self.assertEqual(prior,private_log(slot,gen-1))
            self.assertNotIn(transient.encode(),private_log(slot,gen))
