"""Native stale-preparation regression using the real paired input path."""
import asyncio
from unittest.mock import patch

import test_managed_direct as base
from continuity_fixture import AsyncCase
from test_managed_native import until

from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling


class PendingRevision(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post

    def test_pending_paired_revision_yields_then_latest_input_is_presented_once(self):
        async def run(j,thread,gate,provider):
            entered,release=asyncio.Event(),asyncio.Event()
            original=gate._dispatch
            async def blocked(item,plan):
                if item.invocation.role=="monolith" and not entered.is_set():
                    entered.set()
                    await release.wait()
                return await original(item,plan)

            async def model(packet,activity,_wire):
                self.assertIn("new harbour revision",packet.raw.decode())
                self.assertEqual(packet.manifest["first_reply"]["ticket"],latest)
                return bound_receipt(packet,"rejected",reason="output_limit",
                    activity=packet.envelope["request"],
                    usage={"in_tok":121,"out_tok":58,"think_tok":0},
                    remote_end=True,harness_end=True,retries=0)
            provider.respond=model
            async with Host(gate,self.native) as host:
                dm=Paired(host,self.store,self.start,route=lambda _:((thread,),()))
                first=self.post("old harbour request")
                await dm.poll()
                owner=Cognition(host,direct=dm)
                host.authorize=owner.authorize
                with patch.object(gate,"_dispatch",side_effect=blocked):
                    await owner.opportunity()
                    await asyncio.wait_for(entered.wait(),10)
                    async with gate.inbox.lock:
                        latest=self.post("new harbour revision")
                        revision=asyncio.create_task(dm.poll())
                        try:
                            await until(lambda: CONVERSATION in gate.inbox.deps.pending,5)
                        finally:
                            release.set()
                        stale=await asyncio.wait_for(owner.foreground,15)
                        self.assertFalse(provider.calls or gate.ledger.current() or stale.jobs)
                    await asyncio.wait_for(revision,10)
                    await owner.finish()
                    self.assertEqual(stale.finish,"stale")
                    self.assertEqual((owner.started,owner.ended),(1,1))
                    self.assertIsNone(owner.done)
                    self.assertIsNone(gate.controls.reason)
                    self.assertEqual(j.get("reply",latest,required=True).data["state"],"queued")
                    self.assertFalse(self.native.rows("reply_claim"))
                    await owner.opportunity()
                    fresh=await asyncio.wait_for(owner.foreground,15)
                    await owner.finish()
                    self.assertEqual(fresh.finish,"output_limit")
                    self.assertEqual(len(provider.calls),1)
                    self.assertEqual(len(gate.ledger.current()),1)
                    self.assertFalse(gate.ledger.pending())
                    self.assertFalse(self.native.rows("reply_claim"))
                    self.assertNotEqual(first,latest)

        self.drive(run,paired_dm=True,options={"workspace":True},duration=240000,rounds=2,
                   scheduling=Scheduling(shared_mind=True,unified_agency=True,exploration=False))
