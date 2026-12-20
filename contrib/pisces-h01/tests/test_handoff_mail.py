"""A maintenance attempt while the operator-side exchange is validating a real post lease."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01 import budget
from pisces_h01.codec import Rejected,canonical,hashed
from pisces_h01.continuity import feedback
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay,uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from sandbox import period_echo
from sandbox import managed_period as owner, period_status as status, sealed
from sandbox.native import Native
from test_dual_vault import old_checkout
from test_managed_native import bash
import test_managed_direct as direct


def record(filename,data):
    if os.getenv("H01_EVIDENCE"):
        (Path(os.environ["H01_EVIDENCE"])/filename).write_text(canonical(data))


class Interlock(unittest.TestCase):
    def test_M05_M07_maintenance_excludes_in_progress_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp).resolve()
            slot=base/"slot"
            old=old_checkout(base)/"deploy/pisces-night"
            init=subprocess.run([old,"--offline",slot,"--once"],input=b"Earlier chapter",
                    env=sealed.BASE_ENV,capture_output=True,timeout=155)
            self.assertEqual(init.returncode,0)
            prior=owner.offline_store
            gates=[]
            def factory(p,stack):
                store=prior(p,stack)
                previous=store.rpc
                def simulated(token,method,data):
                    if method=="auth.test" and not gates and any(p.path.glob("mail-attempt-*")):
                        self.assertFalse(list(p.path.glob("mail-receipt-*")))
                        with self.assertRaisesRegex(Rejected,"mail_in_progress"):
                            status.control(str(slot),"drain-quiet")
                        self.assertFalse((p.path/"drain").exists() or (p.path/"halt").exists())
                        gates.append(True)
                    return previous(token,method,data)
                store.rpc=simulated
                return store
            with patch.object(owner,"offline_store",factory):
                owner.entry("offline-long",str(slot))
            path,=slot.glob("v2-*")
            final=owner.read(path/"sealed")
            stats=status.control(str(slot),"status")
            self.assertEqual(gates,[True])
            self.assertEqual((path/"mail-edge").read_bytes(),b"")
            self.assertTrue(final["stopped"] and final["ok"] and final["replay_matches"])
            self.assertFalse(stats["active"] or stats["unresolved"] or stats["messages"]["fault"])
            self.assertEqual(stats["messages"]["skipped"],0)
            self.assertGreater(stats["messages"]["simulated"],0)
            self.assertEqual(stats["messages"]["delivered"],0)
            self.assertFalse((path/"drain").exists())
            record("maintenance.json",dict(simulated=stats["messages"]["simulated"],
                     skipped=0,delivered=0,handoffs_refused=len(gates),replayed=True))

    def test_M07_guard_cannot_hold_emergency_stop(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            path=base/"g"
            path.mkdir(mode=0o700)
            with (base/"guard").open("xb") as f, (path/"grant").open("xb") as g:
                for file in (f,g):
                    os.fchmod(file.fileno(),0o600)
                    fcntl.flock(file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                curr=(path,{},SimpleNamespace(terra_spent=None))
                with status.mail_section(path):
                    with self.assertRaisesRegex(Rejected,"mail_in_progress"):
                        with status.mail_section(path,maintenance=True):
                            self.fail()
                    for event in ("halt","drain"):
                        self.assertTrue(status.mark(base,curr,event)["requested"])
                        self.assertTrue((path/event).is_file())
                with status.mail_section(path,maintenance=True):
                    pass

    def test_M07_guard_survives_gap_between_poll_and_pulse(self):
        from sandbox import slack_pair
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            status.after_input(path,0)
            slack_pair.atomic(path/"mail-edge",b"")
            at=(path/"mail-edge").stat().st_mtime_ns//1000000
            with self.assertRaisesRegex(Rejected,"mail_in_progress"):
                status.after_input(path,at+14999)
            status.after_input(path,at+15000)

    def test_M07_guard_refuses_stale_and_unsettled(self):
        view=dict(active=True,eligible=True,linked=True,drain_requested=False,
                  stop_requested=False,last_poll=97,role="monolith",
                  messages=dict(fault=False,unknown=False,unconfirmed=0),
                  counters=dict(unanswered=0,mailbox=0,queued=0,tools=0))
        now=100000
        unit=dict(end=now-14999,sample=dict(role="responder"),resolved=True)
        status.maintenance_ready(view,[],now)
        for v in [dict(role="notes"),dict(eligible=False),dict(last_poll=78),
                  dict(counters=dict(view["counters"],unanswered=1)),
                  dict(messages=dict(view["messages"],unconfirmed=1))]:
            with self.assertRaisesRegex(Rejected,"mail_in_progress"):
                status.maintenance_ready(dict(view,**v),[],now)
        with self.assertRaisesRegex(Rejected,"mail_in_progress"):
            status.maintenance_ready(view,[unit],now)
        status.maintenance_ready(view,[dict(unit,end=now-15000)],now)


class Recall(AsyncCase):
    setUp=direct.Direct.setUp
    post=direct.Direct.post
    count=direct.Direct.count

    def test_M05_C11_old_reply_can_be_recalled_without_a_new_message_or_permission(self):
        word,answer=direct.nonce(6),direct.nonce(7)
        question="What about "+word
        text="On the next visit, consider more than the shortest description of the observations. Next try "+answer
        async def run():
            async def apply(packet,active,q):
                return text if packet.envelope["role"]=="responder" else "One detail."
            async with self.env(paired_dm=True,respond=apply) as (j,t,g,p):
                async with Host(g,self.native) as h:
                    dm=Paired(h,self.store,self.start)
                    self.post(question)
                    ident=await dm.poll()
                    await dm.respond()
                    r=j.get("reply",ident).data
                    self.assertEqual(r["state"],"simulated")
                    bind=hashed(r["ticket"]["address"])
                    self.assertEqual(self.count(),1)
                    with self.store.locked():
                        binding=self.store.verify()["binding"]
                        self.assertEqual(period_echo.verified_pair(self.store,j.instance,binding),bind)
                        with self.assertRaisesRegex(Rejected,"feedback_pairing"):
                            period_echo.verified_pair(self.store,uuid4(),binding)
                # Move the original exchange outside both the recent stream and the
                # 70-character Sent preview. A short reply can already be visible there.
                for _ in range(26):
                    self.native.append("thought",source="monolith",content=direct.nonce(8))
            cap=self.control.directory/budget.FILENAME
            cap.rename(cap.with_name("closed-1.sqlite"))
            n=Native(self.home,resume=True,personal=True)
            self.addCleanup(n.stop)
            async with self.env(paired_dm=True,profile=profile(),options=dict(workspace=True)) as (j,t,g,p):
                self.assertEqual(j.epoch,2)
                with self.assertRaisesRegex(Rejected,"history_scope"):
                    feedback.recall(j,g.grant,None)
                self.assertEqual(feedback.recall(j,g.grant,hashed(uuid4()))[0]["exchanges"],[])
                g.compiler.pair_digest=bind
                self.assertIsNone(g.previous_feedback)
                def serve(calls):
                    messages=calls[-1]["messages"]
                    if len(calls)==1:
                        self.assertNotIn(answer,canonical(messages))
                        self.assertIn("continuity conversation",canonical(messages))
                        return chat(tools=[call("sandbox_job","continuity conversation")])
                    res=json.loads([m for m in messages if m["role"]=="tool"][-1]["content"])
                    self.assertEqual(res["rc"],0,res.get("stderr"))
                    item,=json.loads(res["stdout"])["exchanges"]
                    self.assertEqual(item["received"],question)
                    part,=item["parts"]
                    self.assertEqual((part["text"],part["state"]),(text,"simulated"))
                    found=item["received"].split()[-1]+part["text"].split()[-1]
                    return chat(bash("printf %s "+found+" > compared\nFINAL='Compared.'"))
                service=HTTP(serve)
                g.providers["deepseek"]=DeepSeek(p.profile,service)
                async with Host(g,n) as h:
                    result=await h.step(t)
                    if service.failure:raise service.failure
                    self.assertEqual(result.finish,"local_final")
                self.assertEqual(len(service.calls),2)
                self.assertEqual((n.work/"compared").read_text(),word+answer)
                self.assertEqual(self.count(),1)
                self.assertFalse(j.get("access","feedback."+ident))
                record("recall.json",dict(epochs=j.epoch,submissions=2,prior_delivery="simulated",
                       verified_words=True,changed_action=True,new_delivery_rights=0,posts_after=1))
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        asyncio.run(asyncio.wait_for(run(),timeout=130))
