"""Local-only new owner never bypasses earlier unresolved provider receipts."""
import asyncio
from dataclasses import replace
from continuity_fixture import invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity.ledger import unknown
from pisces_h01.continuity.journal import Journal,replay
from test_grounded_motivation_research import EvidenceMotivation

class LocalReconciliation(EvidenceMotivation):
    def test_new_local_owner_requires_reconciliation_of_prior_unknown(self):
        async def run():
            j=Journal(self.control,clock=self.clock,monotonic=lambda:self.clock()/1000)
            async def lost(packet,activity,q):return unknown(packet,"lost_stream")
            async with self.env(journal=j,respond=lost,clock=dict(now=self.clock,monotonic=lambda:self.clock()/1000)) as (_,t,g,p):
                out=await g.submit(invoke(t))
                self.assertEqual(out.state,"unknown")
                old=g.j.get("unit",out.id).ref
                self.assertEqual(len(p.calls),1)
            cfg=self.options();cfg["journal"]=j
            cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True,h02_local_only=True)
            with self.assertRaisesRegex(Rejected,"reconciliation_required"):
                async with self.env(**cfg):self.fail("unreconciled local owner admitted")
            self.assertEqual(j.get("unit",out.id).ref,old)
            self.assertEqual(j.get("unit",out.id).data["state"],"unknown")
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(any(k.data.get("schema")=="pisces.h02-dynamics/1" for k in j.items("cursor").values()))
            print("prior unknown retained, signed local startup rejected",flush=True)
        asyncio.run(asyncio.wait_for(run(),30))
