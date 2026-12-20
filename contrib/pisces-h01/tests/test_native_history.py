"""Headlong context under a paid paired grant. No network or real identity."""
import asyncio
from dataclasses import asdict,replace
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import unittest

from continuity_fixture import AsyncCase,Provider,invoke
from deep_fixture import HTTP,call,chat
from pisces_h01.codec import Rejected,canonical,hashed
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Grant,MIXED,window,Backend
from pisces_h01.meter import TARGET,INPUT_FRAME
from pisces_h01.continuity.providers import compat,secure_http,deep_history
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
from sandbox import period_span
import test_managed_direct as base
from test_managed_messages import outbound,info
from test_managed_native import bash,until
import test_period_span


def save(name,x):
    if os.getenv("H01_EVIDENCE"):
        (Path(os.environ["H01_EVIDENCE"])/name).write_text(canonical(x))


def settings(calls=16):
    profile=companion(calls,"synthetic",money=True,extended=True,output=15000,target=TARGET)
    return dict(paired_dm=True,options=dict(workspace=True),extra=(Provider(profile),),
                policy_version=MIXED,calls=calls,tool_seconds=20,receive=15000,
                flash_paid_micro=1337,terra_spent=2023,
                profile=window(Backend("codex","gpt-offline-terra","codex_ephemeral",calls,
                    ("synthetic",),max_output=15000)),scheduling=Scheduling().window())


class PairedWindow(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def test_long_native_history_and_scoped_activity_on_real_interruption(self):
        opts=settings()
        question=base.nonce(9)
        private=base.nonce(10)
        own=base.nonce(10)
        stamps=[base.nonce(7) for _ in range(8)]
        n=len(stamps)
        evidence={}
        async def scenario(j,tid,g,p):
            arrived=asyncio.Event()
            release=asyncio.Event()
            async def deep(calls):
                i=len(calls)-1
                if not i:
                    self.assertIn("continuity help",canonical(calls[0]))
                    self.assertNotIn("The recent stream, memories and summaries remain",canonical(calls[0]))
                if i<n:
                    # Arbitrary observations, no shelf, known topic or command classifier.
                    cmd="printf '%s' '"+stamps[i]+"'; printf '%08800d' 0 | tr 0 x"
                    if i==0:
                        cmd="traj append --field type=thought --field source=monolith --field content="+own+"; "+cmd
                    return chat(tools=[call("sandbox_job",cmd)],opaque=private)
                wire=canonical(calls[-1])
                self.assertGreater(len(wire.encode()),65536)
                for k in stamps:
                    self.assertIn(k+"x"*8800,wire)
                evidence.update(monolith_bytes=len(wire.encode()),native_outputs=n)
                arrived.set()
                await asyncio.wait_for(release.wait(),33)
                return chat(bash("FINAL='A place to return to.'"))
            http=HTTP(deep)
            g.providers["deepseek"]=DeepSeek(g.grant.backends["deepseek"],http)
            async def terra(packet,activity,request):
                if packet.envelope["role"]=="notes":
                    return "No change."
                self.assertEqual(packet.envelope["role"],"responder")
                system,prompt=compat.render(packet,g.grant,False)
                self.assertIn(question,prompt)
                # Same roles. Only verified explicit output from signed activities
                # can cross this boundary. The command, raw stdout and vendor
                # history are outside the responder's scope.
                self.assertNotIn(private,system+prompt)
                self.assertNotIn("--field source=monolith",system+prompt)
                self.assertNotIn(stamps[-1],system+prompt)
                material=info(dict(messages=json.loads(prompt)))["recent_activity"]
                proof=next(m for m in packet.manifest["included"] if m["kind"]=="recent_activity")
                self.assertEqual(proof["hash"],hashed(material))
                self.assertTrue(all(j.events[v]["kind"]=="action.terminal" for v in proof["refs"]))
                self.assertIn(own,canonical(material))
                self.assertEqual(len(material["recent"]),n)
                evidence.update(responder_records=len(proof["refs"]),inner_context=False,
                    responder_bytes=len(packet.raw),private_protocol_absent=True)
                return "My record contains "+own+"."
            errors=[]
            async def verified(*args):
                try:
                    return await terra(*args)
                except Exception as exc:
                    errors.append(exc)
                    raise
            p.respond=verified
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                await dm.poll()
                from sandbox.period_echo import verified_pair
                with self.store.locked():
                    g.compiler.pair_digest=verified_pair(self.store,j.instance,self.store.verify()["binding"])
                self.assertTrue(g.compiler.pair_digest)
                owner=Cognition(host,direct=dm)
                await owner.opportunity()
                try:
                    await until(lambda: arrived.is_set() or http.failure or owner.foreground.done(),60)
                    if http.failure:
                        raise http.failure
                    self.assertTrue(arrived.is_set(),(len(http.calls),[v.data["state"] for v in j.items("unit").values()]))
                    self.post(question)
                    await dm.poll()
                    reply=asyncio.create_task(dm.respond())
                    await until(lambda: any(x.invocation.role=="responder" for x in g.queue))
                finally:
                    release.set()
                await asyncio.gather(owner.foreground,reply)
                if errors:
                    raise errors[0]
                self.assertEqual(outbound(self.native),["My record contains "+own+"."])
                self.assertEqual(self.count(),1)
                self.assertEqual(len(j.items("action")),n+1)
                evidence["paired_simulated"]=1
                save("native-shared-window.json",evidence)
        self.drive(scenario,**opts)


class Limits(unittest.TestCase):
    def test_long_input_is_explicit_and_old_grants_replay(self):
        f=test_period_span.SpanTests()
        f.setUp()
        args=f.g,f.m,uuid4(),f.now,f.now+10800,f.c
        old=period_span.next_grant(*args,live=False,output=15000)
        new=period_span.next_grant(*args,live=False,output=15000,target=TARGET)
        self.assertTrue(new.native_history)
        self.assertFalse(old.native_history)
        for grant in old,new:
            self.assertEqual(Grant.load(json.loads(canonical(asdict(grant)))),grant)
        key="deepseek"
        self.assertEqual(new.backends[key].max_input,TARGET)
        self.assertNotEqual(old.fingerprint,new.fingerprint)
        self.assertEqual(new.choices(key,"monolith"),old.choices(key,"monolith"))
        self.assertEqual(new.choices("codex","responder"),old.choices("codex","responder"))
        self.assertEqual(new.flash_paid_micro,old.flash_paid_micro)
        self.assertEqual(new.terra_spent,old.terra_spent)
        b=new.backends[key]
        self.assertEqual(b.cost_cap,50000000)
        with self.assertRaises(Rejected):
            replace(new,flash_paid_micro=50000001-b.price(b.max_input,b.max_output))
        self.assertEqual(companion(12,"private",money=True,target=TARGET).max_output,4096)
        with self.assertRaises(Rejected):
            companion(12,"private",money=True,target=True)
        with self.assertRaises(Rejected):
            replace(b,max_input=TARGET+1)
        opts=dict(enabled=True,stream=True,effort="max",max_tokens=15000)
        body=deep_history.request_body(b.model,"max",15000,[dict(role="system",content="test"),
            dict(role="user",content="夜"*262144)],stream=True,enabled=True)
        pkg=dict(unit=uuid4(),wire=sha256(body).hexdigest(),options=opts,
                 profile=secure_http.PAIRED_NATIVE,grant=new.fingerprint,context_target_tokens=TARGET)
        self.assertEqual(secure_http.verify(pkg,body,live=False),replace(b,limit=1))
        tag,payload=secure_http.read(BytesIO(secure_http.encode(b"N",body)))
        self.assertEqual((tag,payload),(b"N",body))
        with self.assertRaises(Rejected):
            secure_http.encode(b"B",body)
        with self.assertRaises(Rejected):
            secure_http.encode(b"N",b"a"*(INPUT_FRAME+1))
        with self.assertRaises(Rejected):
            secure_http.verify(dict(pkg,profile=secure_http.PAIRED_LONG),body,live=False)
        save("native-wire.json",dict(framed=len(payload),maximum=b.max_input,
             holds=b.price(b.max_input,b.max_output),prior_preserved=True,ceiling=b.cost_cap))
