"""A real private shelf, dispatcher, read broker, and effect receipts. Simulated data only."""
from __future__ import annotations

import asyncio
import secrets
import tempfile
from pathlib import Path

from native import Native
from continuity_fixture import AsyncCase
from pisces_h01 import library, public_read
from pisces_h01.codec import canonical
from pisces_h01.config import Control, write_private
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.public import ReadLease
from pisces_h01.runtime import session, replay as replay_h01
from sandbox import slack_pair
from sandbox.period_controller import renew_shelf
from sandbox.continuity_vault import unsettled
from test_slack_pair import FakeWeb, OWNER, BINDING, synthetic
from test_managed_native import bash
from test_managed_messages import info
import test_managed_direct as direct


class Reading(AsyncCase):
    post=direct.Direct.post

    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home=Path(d.name)
        self.native=n=Native(self.home,personal=True)
        self.addCleanup(n.stop)
        self.control=Control.create(self.home/"private",n.id,n.root,dict(h01_enabled=True))
        (n.id/"library").mkdir(mode=0o700)
        self.time=1796600005
        self.start=self.time-4
        self.web=FakeWeb()
        self.store=s=slack_pair.Store(self.home/"operator",rpc=self.web,clock=lambda:self.time)
        with s.locked(creating=True):
            write_private(s.owner,canonical(OWNER).encode())
            write_private(s.creds,canonical(dict(token=synthetic(),binding=BINDING,
                                                after=f"{self.start}.000001")).encode())

    def test_C11_C14_M13_private_excerpt_budget_and_receipt(self):
        word="".join(secrets.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(16))
        class Response:
            limit=2
            def __init__(self):
                self.calls=[]
            def perform(self,obj):
                self.calls.append(obj)
                return dict(status="ok",untrusted=True,url="https://example.org/sky",
                    title="Map",text=word+" $(touch not_a_command)",page=1,links=[],
                    more=False,truncated=False)
        wire=Response()
        cmd="printf '%s' '{\"query\":\"polar light\"}' | pisces-h01 web search"
        private=cmd.replace("polar light","unrelated anthology kept private")
        draft="An unrelated anthology kept private."
        card=dict(title="A book of poems",summary="An anthology.",starts=[dict(topic="Rivers",page=1)])
        with session(self.control) as r:
            r.drain()
            library.offer(r,draft,[],1,book=dict(sha256=library.index(draft)["sha256"],card=card))

        async def scenario(j,t,g,p):
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                await asyncio.to_thread(renew_shelf,self.control,2)
                lease=h.broker.public=ReadLease(g,wire,paired=dm)
                g.compiler.horizon.public=lease
                await dm.poll()
                async def mock(pkt,a,q):
                    tools=info(q)["orientation"]["available"]
                    self.assertIn("shelf",tools["private_files"])
                    if len(p.calls)==1:
                        self.assertIn("public_https",tools)
                        return bash("pisces-h01 shelf info\n"+private+" || true\n"+cmd)
                    if len(p.calls)==2:
                        self.assertIn(word,pkt.raw.decode())
                        self.assertIn("A book of poems",pkt.raw.decode())
                        self.assertEqual(tools["public_limit"],1)
                        return bash("printf 'read' > report\nFINAL=done")
                    self.assertNotIn("public_https",tools)
                    self.assertEqual(tools["public_limit"],0)
                    return bash(cmd+" || true\nFINAL=paused")
                p.respond=mock
                a=await h.step(t)
                self.assertEqual(a.finish,"local_final",a.errors)
                self.assertEqual(len(wire.calls),1)
                self.assertEqual(wire.calls[0],dict(index=0,request=public_read.request(
                                        "search",dict(query="polar light"))))
                self.assertEqual((self.native.work/"report").read_text(),"read")
                self.assertFalse((self.native.work/"not_a_command").exists())
                msg=self.post("I have a question.")
                self.assertEqual(await dm.poll(),msg)
                self.assertFalse(lease.available())
                b=await h.step(t)
                self.assertEqual(b.finish,"local_final",b.errors)
                self.assertEqual(len(wire.calls),1)
                self.assertNotIn("unknown",[v.data["state"] for v in j.items("action").values()])
                self.assertEqual([x["kind"] for x in self.native.rows("h01")
                                  if x["kind"].startswith("h01.web.")],
                                  ["h01.web.requested","h01.web.received"])
        self.drive(scenario,web_reads=2,paired_dm=True,options=dict(workspace=True))
        self.assertFalse(unsettled(replay(self.control))["action"])
        self.assertFalse(replay_h01(self.control)["faults"])
        self.assertEqual(len(wire.calls),1)
